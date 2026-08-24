# rep-verify-svc — builds BOTH verify services (rep-audit, rep-grant) from the
# jmpr-elite core. Build context: rep-jolt-work/ (workspace root — jolt-sdk is a
# workspace member). Which binary runs is chosen by SERVICE at start (fly.toml
# per app sets it), so one image serves two apps and jolt-sdk links once.
FROM rust:1.95-bookworm AS build
WORKDIR /app
COPY . .
RUN cargo build --release -p rep-verify-svc

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -r -u 1001 repverify
WORKDIR /app
COPY --from=build /app/target/release/rep-audit /app/rep-audit
COPY --from=build /app/target/release/rep-grant /app/rep-grant
# the audited guest ELF the verdict is pinned to (program_id derives from it)
COPY examples/rep-verify-svc/assets/jmpr-elite-guest.elf /app/jmpr-elite-guest.elf
# dory-pcs derives its URS cache dir from $HOME (get_storage_path) and panics if
# it cannot create it. `useradd -r` gives no home and no $HOME, so point HOME at
# the mounted volume: the 26 MB URS is derived once and survives restarts.
RUN mkdir -p /data/home && chown -R 1001:1001 /data
USER repverify
ENV HOME=/data/home
ENV ELF_PATH=/app/jmpr-elite-guest.elf
ENV VERDICT_LOG=/data/verdicts.jsonl
ENV PORT=8080
EXPOSE 8080
CMD ["/bin/sh", "-c", "exec /app/${SERVICE:-rep-audit}"]
