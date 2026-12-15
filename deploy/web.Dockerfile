# Giao diện React: build bằng Node rồi phục vụ file tĩnh bằng Caddy (kèm HTTPS, mật khẩu, chuyển /api sang backend).
FROM node:22-alpine AS build
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM caddy:2-alpine
COPY --from=build /web/dist /srv
COPY deploy/Caddyfile /etc/caddy/Caddyfile
