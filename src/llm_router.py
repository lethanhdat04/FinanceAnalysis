"""Định tuyến LLM: Claude (Anthropic API) là nhà cung cấp chính, Groq là dự phòng khi Claude không dùng được.

Các module khác (llm, assistant, agent) gửi request theo dạng chat.completions của Groq (OpenAI). LLMRouter nhận
đúng dạng đó, chuyển sang Messages API của Claude và chuyển phản hồi về lại dạng cũ, nên phía gọi không phải đổi.

Khi nào dùng Groq (xem _fallback_reason):
- hết credit / sai key / không có quyền: tạm ngừng Claude CLAUDE_COOLDOWN_S giây (mặc định 1 giờ) rồi thử lại;
- bị giới hạn tốc độ (429, sau khi SDK đã tự thử lại): tạm ngừng theo retry-after;
- máy chủ Claude lỗi / quá tải (5xx, 529) hoặc lỗi mạng: tạm ngừng 60 giây;
- Claude từ chối trả lời (stop_reason "refusal", sau cả fallback phía máy chủ): chỉ chuyển lượt đó.
Lỗi 400 khác (request sai) không chuyển sang Groq mà báo lỗi, để không che giấu lỗi của code.

Những điểm riêng của Claude Sonnet 5.5 / Opus 5.5 được xử lý ở đây:
- thinking luôn bật; độ sâu điều khiển bằng output_config.effort (reasoning_effort của Groq dùng chung tên mức);
- không gửi temperature (hai model này trả 400 với tham số lấy mẫu khác mặc định);
- thinking block phải được gửi lại nguyên vẹn trong vòng gọi công cụ: router nhớ nội dung gốc của mỗi lượt có
  tool_use (theo mã lời gọi) và dùng lại khi lượt đó xuất hiện trong lịch sử;
- trợ lý có cắt bớt lịch sử cũ, nên request đặt prefix_mismatch_behavior = "drop_block": thinking block không còn
  hợp lệ bị bỏ thay vì lỗi 400;
- bật fallback phía máy chủ ("default") khi bộ lọc an toàn từ chối nhầm, và prompt caching tự động.

Cấu hình (.env): ANTHROPIC_API_KEY, CLAUDE_MODEL (mặc định claude-sonnet-5-5), CLAUDE_MODEL_FAST (mặc định = CLAUDE_MODEL),
LLM_PROVIDER = auto (Claude rồi Groq) | claude | groq.
"""
import json
import logging
import os
import re
import time
from types import SimpleNamespace as NS

log = logging.getLogger(__name__)

# Sonnet 5.5: cùng hồ sơ thử, chất lượng và kiểm chứng ngang Opus 5.5 nhưng rẻ hơn ~58% và nhanh hơn ~40% (14/11/2026)
CLAUDE_MODEL = os.getenv('CLAUDE_MODEL', 'claude-sonnet-5-5')
CLAUDE_MODEL_FAST = os.getenv('CLAUDE_MODEL_FAST', CLAUDE_MODEL)
CLAUDE_MAX_TOKENS = 16000          # thinking tính vào max_tokens: để rộng hơn hẳn mức Groq cần
CLAUDE_COOLDOWN_S = float(os.getenv('CLAUDE_COOLDOWN_S', 3600))
BETAS = ['server-side-fallback-2026-07-01', 'thinking-binding-controls-2026-08-01']
RAW_CACHE_MAX = 2000


class LLMUnavailable(RuntimeError):
    """Không nhà cung cấp nào dùng được (API phía gọi đã bắt RuntimeError và trả 503)."""


# ---------------------------------------------------------------- chuyển đổi request / phản hồi

def to_claude_tools(tools: list[dict]) -> list[dict]:
    return [{'name': t['function']['name'], 'description': t['function'].get('description', ''),
             'input_schema': t['function']['parameters']} for t in tools or []]


def _claude_content(content):
    """Nội dung tin nhắn user dạng OpenAI -> Claude. Chuỗi giữ nguyên; phần ảnh 'image_url' với data URL base64
    (dùng khi đọc hóa đơn) đổi thành khối 'image' của Claude."""
    if not isinstance(content, list):
        return content
    out = []
    for part in content:
        if part.get('type') == 'image_url':
            url = part['image_url']['url']
            m = re.match(r'data:([^;]+);base64,(.*)', url, re.S)
            if not m:
                raise ValueError('Chỉ hỗ trợ ảnh dạng data URL base64')
            out.append({'type': 'image', 'source': {'type': 'base64', 'media_type': m.group(1), 'data': m.group(2)}})
        else:
            out.append(part)
    return out


def to_claude_messages(messages: list[dict], raw_turns: dict) -> tuple[str, list[dict]]:
    """Hội thoại dạng OpenAI -> (system, messages của Claude). Kết quả công cụ liên tiếp gộp vào MỘT tin nhắn user."""
    system = '\n\n'.join(m['content'] for m in messages if m['role'] == 'system' and m.get('content'))
    out = []
    for m in messages:
        role = m['role']
        if role == 'system':
            continue
        if role == 'user':
            out.append({'role': 'user', 'content': _claude_content(m['content'])})
        elif role == 'tool':
            block = {'type': 'tool_result', 'tool_use_id': m['tool_call_id'], 'content': m.get('content') or ''}
            if out and out[-1]['role'] == 'user' and isinstance(out[-1]['content'], list) \
                    and all(b.get('type') == 'tool_result' for b in out[-1]['content']):
                out[-1]['content'].append(block)
            else:
                out.append({'role': 'user', 'content': [block]})
        elif role == 'assistant':
            calls = m.get('tool_calls') or []
            raw = raw_turns.get(calls[0]['id']) if calls else None
            if raw is not None:                 # lượt do Claude sinh: gửi lại nguyên vẹn (cả thinking block)
                out.append({'role': 'assistant', 'content': raw})
                continue
            content = [{'type': 'text', 'text': m['content']}] if m.get('content') else []
            content += [{'type': 'tool_use', 'id': c['id'], 'name': c['function']['name'],
                         'input': json.loads(c['function'].get('arguments') or '{}')} for c in calls]
            if content:                         # lượt rỗng (vd do Groq sinh) thì bỏ qua
                out.append({'role': 'assistant', 'content': content})
    return system, out


def _tool_call(block) -> NS:
    data = {'id': block.id, 'type': 'function',
            'function': {'name': block.name, 'arguments': json.dumps(block.input, ensure_ascii=False)}}
    return NS(id=block.id, type='function', function=NS(name=block.name, arguments=data['function']['arguments']),
              model_dump=lambda d=data: json.loads(json.dumps(d)))


def from_claude_response(resp, elapsed: float) -> NS:
    """Phản hồi Messages API -> dạng chat.completions (choices[0].message, usage) mà phía gọi đang dùng."""
    text = ''.join(b.text for b in resp.content if b.type == 'text')
    calls = [_tool_call(b) for b in resp.content if b.type == 'tool_use']
    u = resp.usage
    prompt = (u.input_tokens or 0) + (getattr(u, 'cache_creation_input_tokens', 0) or 0) \
        + (getattr(u, 'cache_read_input_tokens', 0) or 0)
    usage = NS(prompt_tokens=prompt, completion_tokens=u.output_tokens or 0, total_tokens=prompt + (u.output_tokens or 0),
               total_time=round(elapsed, 3), cache_read_tokens=getattr(u, 'cache_read_input_tokens', 0) or 0)
    return NS(choices=[NS(message=NS(content=text or None, tool_calls=calls or None), finish_reason=resp.stop_reason)],
              usage=usage, model=resp.model, provider='claude')


# ---------------------------------------------------------------- bộ định tuyến

class LLMRouter:
    def __init__(self, claude=None, groq=None, claude_model: str = CLAUDE_MODEL, claude_model_fast: str = CLAUDE_MODEL_FAST,
                 groq_fast_model: str | None = None, groq_default_model: str | None = None):
        self.claude, self.groq = claude, groq
        self.claude_model, self.claude_model_fast = claude_model, claude_model_fast
        self.groq_fast_model, self.groq_default_model = groq_fast_model, groq_default_model
        self.claude_paused_until = 0.0
        self.last_fallback: str | None = None       # lý do lần chuyển sang Groq gần nhất (hiển thị / ghi log)
        self._raw_turns: dict[str, list] = {}

    # -------------------------------------------------------- tiện ích
    @property
    def claude_available(self) -> bool:
        return self.claude is not None and time.time() >= self.claude_paused_until

    def _pause(self, seconds: float, reason: str):
        self.claude_paused_until = max(self.claude_paused_until, time.time() + seconds)
        self.last_fallback = reason
        log.warning('Tạm dùng Groq thay Claude trong %.0f giây: %s', seconds, reason)

    def _claude_model_for(self, requested: str | None) -> str:
        if requested and requested.startswith('claude'):
            return requested
        return self.claude_model_fast if requested and requested == self.groq_fast_model else self.claude_model

    def _groq_model_for(self, requested: str | None) -> str:
        return self.groq_default_model if not requested or requested.startswith('claude') else requested

    # -------------------------------------------------------- gọi
    def create(self, groq_call, **kw):
        """groq_call(client, **kw): hàm gọi Groq (có xử lý giới hạn tốc độ) dùng khi chuyển sang dự phòng."""
        if self.claude_available:
            try:
                resp = self._claude_create(**kw)
                if resp is not None:
                    return resp
            except _ClaudeUnusable as e:
                self._pause(e.seconds, e.reason)
            if self.groq is None:
                raise LLMUnavailable(f'Claude không dùng được ({self.last_fallback}) và chưa cấu hình Groq')
        if self.groq is None:
            wait = max(0, self.claude_paused_until - time.time())
            raise LLMUnavailable(f'Claude tạm ngừng thêm {wait:.0f} giây ({self.last_fallback}) và chưa cấu hình Groq'
                                 if self.claude is not None else 'Chưa cấu hình ANTHROPIC_API_KEY hay GROQ_API_KEY')
        resp = groq_call(self.groq, **{**kw, 'model': self._groq_model_for(kw.get('model'))})
        try:
            resp.provider = 'groq'
        except Exception:                           # đối tượng của Groq SDK có thể không cho gán thuộc tính lạ
            pass
        return resp

    def _claude_create(self, model=None, messages=(), tools=None, tool_choice=None, response_format=None,
                       reasoning_effort=None, max_completion_tokens=None, temperature=None, **_):
        import anthropic

        system, msgs = to_claude_messages(list(messages), self._raw_turns)
        params = {
            'model': self._claude_model_for(model),
            'max_tokens': max(CLAUDE_MAX_TOKENS, max_completion_tokens or 0),
            'messages': msgs,
            'betas': BETAS,
            'fallbacks': 'default',                  # bộ lọc an toàn từ chối nhầm -> máy chủ chạy lại trên model khác
            'thinking': {'type': 'adaptive', 'block_binding': {'prefix_mismatch_behavior': 'drop_block'}},
            'cache_control': {'type': 'ephemeral'},  # prompt caching tự động (vòng công cụ gửi lại cùng tiền tố)
        }
        if system:
            params['system'] = system
        output_config = {}
        if reasoning_effort:
            output_config['effort'] = reasoning_effort
        if response_format and response_format.get('type') == 'json_schema':
            output_config['format'] = {'type': 'json_schema', 'schema': response_format['json_schema']['schema']}
        if output_config:
            params['output_config'] = output_config
        if tools:
            params['tools'] = to_claude_tools(tools)
            params['tool_choice'] = {'type': 'auto'}  # Sonnet/Opus 5.5 không nhận any/tool; phía gọi chỉ dùng auto

        t0 = time.time()
        try:
            resp = self.claude.beta.messages.create(**params)
        except anthropic.AuthenticationError as e:
            raise _ClaudeUnusable(CLAUDE_COOLDOWN_S, f'sai hoặc thiếu API key: {e.message}') from e
        except anthropic.PermissionDeniedError as e:
            raise _ClaudeUnusable(CLAUDE_COOLDOWN_S, f'không có quyền: {e.message}') from e
        except anthropic.RateLimitError as e:
            retry = float(e.response.headers.get('retry-after', 60) or 60)
            raise _ClaudeUnusable(retry, f'giới hạn tốc độ (429), thử lại sau {retry:.0f} giây') from e
        except anthropic.BadRequestError as e:
            msg = str(e.message).lower()
            if 'credit balance' in msg or 'billing' in msg:
                raise _ClaudeUnusable(CLAUDE_COOLDOWN_S, f'hết credit: {e.message}') from e
            raise
        except anthropic.APIStatusError as e:
            if e.status_code >= 500:
                raise _ClaudeUnusable(60, f'máy chủ Claude lỗi {e.status_code}') from e
            raise
        except anthropic.APIConnectionError as e:
            raise _ClaudeUnusable(60, f'lỗi kết nối: {e}') from e

        if resp.stop_reason == 'refusal':           # cả chuỗi fallback phía máy chủ đều từ chối -> lượt này dùng Groq
            cat = getattr(getattr(resp, 'stop_details', None), 'category', None)
            self.last_fallback = f'Claude từ chối ({cat})'
            log.warning('Claude từ chối trả lời (%s), chuyển lượt này sang Groq', cat)
            return None
        out = from_claude_response(resp, time.time() - t0)
        fallback_ran = any(b.type == 'fallback' for b in resp.content)
        calls = [b for b in resp.content if b.type == 'tool_use']
        if calls and not fallback_ran:              # nhớ nguyên văn lượt có tool_use để gửi lại cả thinking block
            if len(self._raw_turns) >= RAW_CACHE_MAX:
                for k in list(self._raw_turns)[:RAW_CACHE_MAX // 2]:
                    self._raw_turns.pop(k)
            self._raw_turns[calls[0].id] = [b.to_dict() for b in resp.content]
        return out


class _ClaudeUnusable(Exception):
    def __init__(self, seconds: float, reason: str):
        super().__init__(reason)
        self.seconds, self.reason = seconds, reason
