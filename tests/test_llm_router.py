"""Kiểm thử định tuyến LLM: Claude là chính, Groq dự phòng (client giả lập, không gọi API thật)."""
import json
import time
from types import SimpleNamespace as NS

import anthropic
import httpx2
import pytest
from anthropic.types.beta import BetaTextBlock, BetaThinkingBlock, BetaToolUseBlock

from src.llm import chat
from src.llm_router import LLMRouter, LLMUnavailable, to_claude_messages

REQ = httpx2.Request('POST', 'https://api.anthropic.com/v1/messages')


def claude_resp(*blocks, stop='end_turn', model='claude-opus-5-5'):
    return NS(content=list(blocks), stop_reason=stop, model=model, stop_details=None,
              usage=NS(input_tokens=100, output_tokens=20, cache_creation_input_tokens=0, cache_read_input_tokens=50))


def fake_claude(*items):
    """items: phản hồi hoặc ngoại lệ trả về lần lượt; ghi lại các request."""
    queue, sent = list(items), []

    def create(**kw):
        sent.append(json.loads(json.dumps(kw, default=str)))
        x = queue.pop(0)
        if isinstance(x, Exception):
            raise x
        return x
    return NS(beta=NS(messages=NS(create=create)), sent=sent)


def fake_groq(*contents):
    queue, sent = list(contents), []

    def create(**kw):
        sent.append(kw)
        return NS(choices=[NS(message=NS(content=queue.pop(0), tool_calls=None))], model=kw['model'],
                  usage=NS(prompt_tokens=10, completion_tokens=5, total_time=0.1))
    return NS(chat=NS(completions=NS(create=create)), sent=sent)


def router(claude=None, groq=None):
    return LLMRouter(claude=claude, groq=groq, claude_model='claude-opus-5-5', claude_model_fast='claude-opus-5-5',
                     groq_fast_model='openai/gpt-oss-20b', groq_default_model='openai/gpt-oss-120b')


TOOLS = [{'type': 'function', 'function': {'name': 'lookup', 'description': 'Tra cứu',
                                           'parameters': {'type': 'object', 'properties': {'id': {'type': 'string'}},
                                                          'required': ['id'], 'additionalProperties': False}}}]


def test_request_is_translated_for_claude_without_unsupported_parameters():
    c = fake_claude(claude_resp(BetaTextBlock(type='text', text='{"a": 1}')))
    schema = {'type': 'object', 'properties': {'a': {'type': 'integer'}}, 'required': ['a'], 'additionalProperties': False}
    out = chat(router(c), model='openai/gpt-oss-120b', temperature=0.2, reasoning_effort='low',
               messages=[{'role': 'system', 'content': 'Hệ thống'}, {'role': 'user', 'content': 'Hỏi'}],
               response_format={'type': 'json_schema', 'json_schema': {'name': 'x', 'strict': True, 'schema': schema}})
    req = c.sent[0]
    assert req['model'] == 'claude-opus-5-5' and 'temperature' not in req and req['system'] == 'Hệ thống'
    assert req['output_config'] == {'effort': 'low', 'format': {'type': 'json_schema', 'schema': schema}}
    assert req['thinking']['type'] == 'adaptive' and req['fallbacks'] == 'default'
    assert req['thinking']['block_binding']['prefix_mismatch_behavior'] == 'drop_block'
    assert req['max_tokens'] >= 16000 and req['messages'] == [{'role': 'user', 'content': 'Hỏi'}]
    assert out.choices[0].message.content == '{"a": 1}' and out.model == 'claude-opus-5-5' and out.provider == 'claude'
    assert out.usage.prompt_tokens == 150 and out.usage.completion_tokens == 20


def test_tool_loop_replays_claude_turn_verbatim_and_groups_tool_results():
    turn = claude_resp(BetaThinkingBlock(type='thinking', thinking='', signature='sig1'),
                       BetaToolUseBlock(type='tool_use', id='toolu_1', name='lookup', input={'id': 't1'}),
                       BetaToolUseBlock(type='tool_use', id='toolu_2', name='lookup', input={'id': 't2'}), stop='tool_use')
    c = fake_claude(turn, claude_resp(BetaTextBlock(type='text', text='Xong')))
    r = router(c)
    msgs = [{'role': 'system', 'content': 'S'}, {'role': 'user', 'content': 'Q'}]
    first = chat(r, model='m', messages=msgs, tools=TOOLS, tool_choice='auto')
    calls = first.choices[0].message.tool_calls
    assert [json.loads(x.function.arguments) for x in calls] == [{'id': 't1'}, {'id': 't2'}]
    msgs.append({'role': 'assistant', 'content': '', 'tool_calls': [x.model_dump() for x in calls]})
    msgs += [{'role': 'tool', 'tool_call_id': x.id, 'name': 'lookup', 'content': '{"ok": 1}'} for x in calls]
    chat(r, model='m', messages=msgs, tools=TOOLS, tool_choice='auto')
    second = c.sent[1]
    assert second['tools'][0]['name'] == 'lookup' and second['tool_choice'] == {'type': 'auto'}
    assistant = second['messages'][1]
    assert assistant['content'][0] == {'signature': 'sig1', 'thinking': '', 'type': 'thinking'}   # thinking gửi lại nguyên vẹn
    results = second['messages'][2]
    assert results['role'] == 'user' and [b['tool_use_id'] for b in results['content']] == ['toolu_1', 'toolu_2']


def test_groq_turns_in_history_are_converted_without_thinking():
    msgs = [{'role': 'user', 'content': 'Q'},
            {'role': 'assistant', 'content': 'Để tôi xem', 'tool_calls': [
                {'id': 'call_1', 'type': 'function', 'function': {'name': 'lookup', 'arguments': '{"id": "t1"}'}}]},
            {'role': 'tool', 'tool_call_id': 'call_1', 'name': 'lookup', 'content': 'kết quả'},
            {'role': 'assistant', 'content': ''}]                                      # lượt rỗng bị bỏ
    system, out = to_claude_messages(msgs, {})
    assert system == '' and len(out) == 3
    assert out[1]['content'] == [{'type': 'text', 'text': 'Để tôi xem'},
                                 {'type': 'tool_use', 'id': 'call_1', 'name': 'lookup', 'input': {'id': 't1'}}]


@pytest.mark.parametrize('error, paused', [
    (anthropic.BadRequestError('Your credit balance is too low', response=httpx2.Response(400, request=REQ), body=None), 3000),
    (anthropic.RateLimitError('rate', response=httpx2.Response(429, headers={'retry-after': '30'}, request=REQ), body=None), 25),
    (anthropic.InternalServerError('overloaded', response=httpx2.Response(529, request=REQ), body=None), 50),
    (anthropic.AuthenticationError('bad key', response=httpx2.Response(401, request=REQ), body=None), 3000),
])
def test_claude_outage_falls_back_to_groq_and_pauses_claude(error, paused):
    c, g = fake_claude(error), fake_groq('Groq trả lời', 'Groq lần hai')
    r = router(c, g)
    out = chat(r, model='openai/gpt-oss-20b', messages=[{'role': 'user', 'content': 'Q'}])
    assert out.choices[0].message.content == 'Groq trả lời' and out.provider == 'groq'
    assert g.sent[0]['model'] == 'openai/gpt-oss-20b'                       # đúng tầng model dự phòng
    assert r.claude_paused_until - time.time() > paused
    chat(r, model='openai/gpt-oss-120b', messages=[{'role': 'user', 'content': 'Q2'}])
    assert len(c.sent) == 1 and len(g.sent) == 2                             # đang tạm ngừng: không gọi Claude nữa


def test_refusal_uses_groq_for_that_turn_only():
    c = fake_claude(claude_resp(stop='refusal'), claude_resp(BetaTextBlock(type='text', text='Claude')))
    g = fake_groq('Groq')
    r = router(c, g)
    assert chat(r, model='m', messages=[{'role': 'user', 'content': 'Q'}]).provider == 'groq'
    assert chat(r, model='m', messages=[{'role': 'user', 'content': 'Q'}]).choices[0].message.content == 'Claude'


def test_ordinary_bad_request_is_not_hidden_by_fallback():
    err = anthropic.BadRequestError('messages.0: invalid', response=httpx2.Response(400, request=REQ), body=None)
    r = router(fake_claude(err), fake_groq('Groq'))
    with pytest.raises(anthropic.BadRequestError):
        chat(r, model='m', messages=[{'role': 'user', 'content': 'Q'}])


def test_no_provider_left_is_a_clear_runtime_error():
    err = anthropic.RateLimitError('rate', response=httpx2.Response(429, request=REQ), body=None)
    r = router(fake_claude(err))
    with pytest.raises(LLMUnavailable, match='Groq'):
        chat(r, model='m', messages=[{'role': 'user', 'content': 'Q'}])


def test_get_client_prefers_claude_and_can_be_pinned_to_groq(monkeypatch, tmp_path):
    import src.llm as llm
    monkeypatch.setattr(llm, 'ROOT', tmp_path)                               # không đọc .env thật
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'sk-ant-test')
    monkeypatch.setenv('GROQ_API_KEY', 'gsk_test')
    for k in ('LLM_PROVIDER', 'ANTHROPIC_AUTH_TOKEN', 'ANTHROPIC_PROFILE'):
        monkeypatch.delenv(k, raising=False)
    r = llm.get_client()
    assert isinstance(r, LLMRouter) and r.claude is not None and r.groq is not None
    assert not isinstance(llm.get_client('groq'), LLMRouter)
    monkeypatch.delenv('ANTHROPIC_API_KEY')
    assert llm.get_client().claude is None                                   # chỉ có Groq: vẫn chạy được


def test_image_parts_are_converted_to_claude_image_blocks():
    msgs = [{'role': 'user', 'content': [{'type': 'text', 'text': 'Đọc hóa đơn'},
                                         {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,QUJD'}}]}]
    _, out = to_claude_messages(msgs, {})
    assert out[0]['content'][1] == {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png', 'data': 'QUJD'}}
    assert out[0]['content'][0] == {'type': 'text', 'text': 'Đọc hóa đơn'}
