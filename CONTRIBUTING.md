# Contributing to NeuralForge

Thank you for your interest in contributing to NeuralForge! This document provides guidelines for contributing to the project.

## Development Setup

### Prerequisites
- **Node.js** ≥ 20
- **Rust** (latest stable via [rustup](https://rustup.rs/))
- **Python** ≥ 3.11
- **Tauri CLI**: `npm install -g @tauri-apps/cli`

### Getting Started

1. Clone the repository:
   ```bash
   git clone https://github.com/your-org/neuralforge.git
   cd neuralforge
   ```

2. Install frontend dependencies:
   ```bash
   cd frontend && npm install
   ```

3. Install backend dependencies:
   ```bash
   cd backend && pip install -e ".[dev]"
   ```

4. Install ML engine dependencies:
   ```bash
   cd ml-engine && pip install -e ".[dev]"
   ```

5. Run the development server:
   ```bash
   npm run tauri dev
   ```

## Project Structure

- `frontend/` — React + TypeScript + Tailwind UI
- `backend/` — FastAPI Python backend (runs as Tauri sidecar)
- `ml-engine/` — PyTorch/Lightning training engine
- `src-tauri/` — Rust shell (Tauri 2.x)
- `docs/` — Documentation

## Code Style

- **TypeScript/React**: ESLint + Prettier
- **Python**: Ruff (formatting + linting)
- **Rust**: `cargo fmt` + `cargo clippy`

## Pull Request Process

1. Fork the repository and create a feature branch
2. Make your changes with clear commit messages
3. Ensure all tests pass
4. Submit a pull request with a clear description of the changes

## Reporting Issues

Use GitHub Issues to report bugs or suggest features. Please include:
- Steps to reproduce (for bugs)
- Expected vs actual behavior
- Your OS and hardware details (especially GPU)
