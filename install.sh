#!/bin/bash
# Mnemosyne Installer
# "Memory is reconstructed, not replayed."

set -e

# --- Configuration ---
REPO_URL="https://github.com/mnemosyne-db/mnemosyne"
VENV_NAME=".venv"

# --- Visuals ---
RED='\033[0;31m'
GREEN='\033[0;32m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

print_step() {
    echo -e "${CYAN}==>${NC} ${BLUE}$1${NC}"
}

print_success() {
    echo -e "${GREEN}SUCCESS:${NC} $1"
}

print_error() {
    echo -e "${RED}ERROR:${NC} $1"
}

# --- OS Detection ---
OS="$(uname -s)"
case "${OS}" in
    Linux*)     machine=Linux;;
    Darwin*)    machine=Mac;;
    CYGWIN*)    machine=Windows;;
    MINGW*)     machine=Windows;;
    *)          machine="UNKNOWN:${OS}"
esac

print_step "Detected environment: $machine"

# --- Windows Shell Redirect ---
if [ "$machine" == "Windows" ]; then
    if ! command -v powershell.exe &> /dev/null; then
        print_error "Powershell.exe not found in PATH. Please run in a proper Windows environment."
        exit 1
    fi
fi

# --- Ensure uv is installed ---
if ! command -v uv &> /dev/null; then
    print_step "uv not found. Installing uv..."
    if [ "$machine" == "Windows" ]; then
        powershell.exe -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    else
        curl -LsSf https://astral.sh/uv/install.sh | sh
        source $HOME/.cargo/env
    fi
else
    print_step "uv already installed: $(uv --version)"
fi

# --- Setup Project ---
if [ ! -f "pyproject.toml" ]; then
    print_step "No pyproject.toml found. Cloning Mnemosyne..."
    # If the user is running this via curl | sh, they likely want to clone it
    if ! command -v git &> /dev/null; then
        print_error "git is required to clone the repository."
        exit 1
    fi
    git clone "$REPO_URL" mnemosyne
    cd mnemosyne
else
    print_step "Found existing Mnemosyne project."
fi

# --- Install Dependencies ---
print_step "Syncing environment with uv..."
uv sync --all-extras

# --- Verify Installation ---
print_step "Running test suite..."
uv run pytest

# --- Final Message ---
echo -e "\n${GREEN}============================================================${NC}"
echo -e "${GREEN}   Mnemosyne successfully installed!${NC}"
echo -e "${GREEN}============================================================${NC}\n"
echo -e "To get started:"
echo -e "  ${CYAN}cd mnemosyne${NC}"
echo -e "  ${CYAN}uv run python examples/basic_usage.py${NC}\n"
echo -e "Memory is reconstructed, not replayed. Happy building."
