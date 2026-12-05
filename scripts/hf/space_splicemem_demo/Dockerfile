FROM public.ecr.aws/whitecircle/halo:blackwell-1.3.0
WORKDIR /app
RUN pip install --no-cache-dir "fastapi[standard]>=0.115.0" "uvicorn[standard]>=0.32.0"
COPY app.py index.html /app/
EXPOSE 7860
CMD ["python3", "-u", "/app/app.py"]
