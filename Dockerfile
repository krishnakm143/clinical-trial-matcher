FROM python:3.11-slim
WORKDIR /app
RUN useradd -m app
COPY pyproject.toml README.md ./
COPY src ./src
COPY data ./data
RUN pip install --no-cache-dir -e .
USER app
EXPOSE 8000
CMD ["uvicorn", "trialmatch.api:app", "--host", "0.0.0.0", "--port", "8000"]
