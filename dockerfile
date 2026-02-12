FROM python:3.10-slim
RUN pip install pocket-tts soundfile tqdm pandas numpy>=2.0
WORKDIR /app
COPY . .
CMD ["python", "main.py"]