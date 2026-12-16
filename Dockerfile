FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=8080
WORKDIR /app
COPY requirements-demo.txt .
RUN --mount=type=secret,id=build_ca,target=/etc/pip-ca.pem \
    if [ -f /etc/pip-ca.pem ]; then export PIP_CERT=/etc/pip-ca.pem; fi && \
    python -m pip install --no-cache-dir -r requirements-demo.txt
COPY --chmod=0644 demo.py .
COPY --chmod=0644 docs/labeling-guidelines.md docs/
RUN chmod 0755 /app/docs
USER 10001:10001
EXPOSE 8080
CMD ["python", "demo.py"]
