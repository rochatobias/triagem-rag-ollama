#!/usr/bin/env bash
# Bootstrap idempotente do ambiente (Ubuntu 24.04+).
# Rode como seu usuário (NÃO com sudo): o script chama sudo só onde precisa.
#   bash scripts/bootstrap-ubuntu.sh
# Fontes:
#   Docker Engine: https://docs.docker.com/engine/install/ubuntu/
#   uv:            https://docs.astral.sh/uv/getting-started/installation/
#   NVIDIA CTK:    https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html
set -euo pipefail

if [[ "${EUID}" -eq 0 ]]; then
  echo "Rode como usuário comum (o script usa sudo internamente)." >&2
  exit 1
fi

TARGET_USER="${USER:-$(id -un)}"
log() { printf '\n==> %s\n' "$*"; }

log "Pacotes base (git, curl, build-essential, ca-certificates)"
sudo apt-get update -y
sudo apt-get install -y git curl build-essential ca-certificates

log "Removendo pacotes Docker não oficiais, se instalados"
conflicting=()
for pkg in docker.io docker-compose docker-compose-v2 docker-doc docker-buildx podman-docker containerd runc; do
  if dpkg-query -W -f='${Status}' "$pkg" 2>/dev/null | grep -q "install ok installed"; then
    conflicting+=("$pkg")
  fi
done
if ((${#conflicting[@]})); then
  sudo apt-get remove -y "${conflicting[@]}"
else
  echo "Nenhum pacote conflitante instalado."
fi

log "Repositório apt oficial do Docker"
sudo install -m 0755 -d /etc/apt/keyrings
if [[ ! -s /etc/apt/keyrings/docker.asc ]]; then
  sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
fi
sudo chmod a+r /etc/apt/keyrings/docker.asc
codename="$(. /etc/os-release && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}")"
sudo tee /etc/apt/sources.list.d/docker.sources >/dev/null <<EOF
Types: deb
URIs: https://download.docker.com/linux/ubuntu
Suites: ${codename}
Components: stable
Architectures: $(dpkg --print-architecture)
Signed-By: /etc/apt/keyrings/docker.asc
EOF
sudo apt-get update -y

log "Docker Engine + plugin Compose"
sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
sudo systemctl enable --now docker

log "Adicionando ${TARGET_USER} ao grupo docker"
if id -nG "${TARGET_USER}" | tr ' ' '\n' | grep -qx docker || getent group docker | cut -d: -f4 | tr ',' '\n' | grep -qx "${TARGET_USER}"; then
  echo "Já está no grupo docker."
else
  # Usuários de AD/SSSD não estão em /etc/passwd e o usermod falha; o gpasswd funciona via NSS.
  sudo gpasswd -a "${TARGET_USER}" docker || sudo usermod -aG docker "${TARGET_USER}"
fi
getent group docker

log "GPU NVIDIA"
if command -v nvidia-smi >/dev/null 2>&1; then
  if ! command -v nvidia-ctk >/dev/null 2>&1; then
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
      | sudo gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
    curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
      | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
      | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
    sudo apt-get update -y
    sudo apt-get install -y nvidia-container-toolkit
  fi
  sudo nvidia-ctk runtime configure --runtime=docker
  sudo systemctl restart docker
else
  echo "Sem GPU NVIDIA (nvidia-smi ausente): seguindo em CPU."
fi

log "uv (sem sudo, em ~/.local/bin)"
if command -v uv >/dev/null 2>&1 || [[ -x "${HOME}/.local/bin/uv" ]]; then
  echo "uv já instalado: $("${HOME}/.local/bin/uv" --version 2>/dev/null || uv --version)"
else
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi

log "Versões"
docker --version || true
docker compose version || sudo docker compose version
"${HOME}/.local/bin/uv" --version 2>/dev/null || uv --version

cat <<'EOF'

Pronto. O grupo docker só vale em sessões novas:
  - faça logout/login, ou
  - rode `newgrp docker` no terminal atual.
EOF
