FROM node:22-bookworm-slim AS build
WORKDIR /repo
COPY packages/shared ./packages/shared
COPY apps/web ./apps/web
RUN cd packages/shared && npm ci && cd ../../apps/web && npm ci
ARG NEXT_PUBLIC_API_URL=http://localhost:8000
ENV NEXT_PUBLIC_API_URL=${NEXT_PUBLIC_API_URL}
RUN cd apps/web && npx next build

FROM node:22-bookworm-slim
WORKDIR /repo/apps/web
COPY --from=build /repo /repo
USER node
EXPOSE 3000
CMD ["npx", "next", "start", "-p", "3000"]
