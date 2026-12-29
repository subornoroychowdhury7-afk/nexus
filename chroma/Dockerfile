FROM chromadb/chroma:1.5.9

ENV IS_PERSISTENT=TRUE
ENV PERSIST_DIRECTORY=/chroma/chroma
ENV ANONYMIZED_TELEMETRY=FALSE

WORKDIR /app
COPY data/approved_reports_seed.json /app/approved_reports_seed.json
COPY scripts/seed_chroma_server.py /app/seed_chroma_server.py
COPY chroma/start.sh /app/start.sh
RUN chmod +x /app/start.sh

EXPOSE 8000
ENTRYPOINT ["/app/start.sh"]
