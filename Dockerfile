FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY hackathon_app.py .

EXPOSE 8000

CMD ["python", "hackathon_app.py"]
