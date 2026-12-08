FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir numpy pandas scikit-learn spacy gensim textblob
COPY scripts ./scripts
COPY data ./data
COPY models ./models
COPY outputs ./outputs
EXPOSE 5000
CMD ["python", "scripts/sentiment_service.py"]
