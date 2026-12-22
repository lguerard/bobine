FROM python:3.12-slim
RUN pip install --no-cache-dir "pillow>=11,<13" "numpy>=2,<3" "psycopg[binary]>=3.2,<4"
WORKDIR /app
# Lisible par l'utilisateur du conteneur, quel que soit l'umask de la machine.
COPY --chmod=a+rX bobine ./bobine
RUN python -m bobine --selftest

ARG BOBINE_VERSION=dev
ENV BOBINE_VERSION=${BOBINE_VERSION} BOBINE_PORT=8103 CONFIG_DIR=/config PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
LABEL org.opencontainers.image.title="Bobine" \
      org.opencontainers.image.description="Range les visages sans nom d'Immich, en apprenant de tes réponses" \
      org.opencontainers.image.source="https://github.com/lguerard/bobine" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.version="${BOBINE_VERSION}"
VOLUME /config
EXPOSE 8103
HEALTHCHECK --interval=1m --timeout=5s --start-period=20s CMD ["python", "-c", "import os,urllib.request as u; u.urlopen('http://127.0.0.1:'+os.environ['BOBINE_PORT']+'/health', timeout=4)"]
CMD ["python", "-m", "bobine"]
