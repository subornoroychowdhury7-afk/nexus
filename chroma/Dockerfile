FROM chromadb/chroma:1.5.9

# The official Chroma image is a Rust server image. The Streamlit app seeds
# verified starter reports through HttpClient after the server becomes available.
ENV IS_PERSISTENT=TRUE
ENV PERSIST_DIRECTORY=/chroma/chroma
ENV ANONYMIZED_TELEMETRY=FALSE

EXPOSE 8000
CMD ["run", "--path", "/chroma/chroma", "--host", "0.0.0.0", "--port", "8000"]
