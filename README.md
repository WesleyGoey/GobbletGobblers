<div align="center">

# 🟠 Gobblet Gobblers 5×5

**A Pygame version of Gobblet Gobblers on a 5×5 board, against a minimax AI with alpha-beta pruning and a deliberately limited memory.**

![Python](https://img.shields.io/badge/python-3670A0?style=flat&logo=python&logoColor=ffdd54)
![Pygame](https://img.shields.io/badge/pygame-2.6-3D9A3D?style=flat)

</div>

> University project at **Universitas Ciputra Surabaya** · Oct – Nov 2026 · Team of 3

## Overview

Gobblet Gobblers is tic-tac-toe where bigger pieces can "gobble" (cover) smaller ones. This version enlarges it to a 5×5 board and pits a human (Blue) against an AI (Orange). The AI searches ahead with minimax and alpha-beta pruning, but, like a human player, it forgets pieces that were covered too many turns ago.

## How to Play

- Each player has 4 small, 4 medium, and 4 large pieces.
- On your turn, place a piece from your reserve or move one of your pieces already on the board.
- A larger piece can cover any smaller piece, including your own.
- Lifting a piece can reveal what was underneath, so a careless move can complete your opponent's line.
- The first to get **5 in a row** (row, column, or diagonal) wins. A game that runs past 5 minutes is a draw.

## AI Design

- **Minimax with alpha-beta pruning**, with move ordering to prune branches earlier
- **Heuristic evaluation** that scores how close each line is to completion
- **Bounded memory**: the AI builds a belief state that only remembers pieces covered within its memory window; older hidden pieces are forgotten
- Runs in a background thread, so the window stays responsive while the AI thinks

| Difficulty | Search depth | Memory window | Notes |
| --- | --- | --- | --- |
| Easy | 1 | 3 turns | 0.1 s time limit and noisy evaluation |
| Medium | 2 | 5 turns | Default |
| Hard | 3 | 8 turns | |

## Alpha-Beta Benchmark

`run_experiments.py` compares plain minimax with alpha-beta on 5 test positions at depth 2:

| Search | Nodes evaluated | Same move chosen |
| --- | --- | --- |
| Minimax | 56,881 | |
| Alpha-beta | 5,898 (**−89.6%**) | 5 of 5 positions |

On a test run, alpha-beta was about 10× faster overall. Times depend on the machine.

## Getting Started

Requires Python 3 and pygame.

```bash
git clone https://github.com/WesleyGoey/GobbletGobblers.git
cd GobbletGobblers
pip install pygame
python main.py
```

Pick Easy, Medium, or Hard with the difficulty buttons, and press **New Game** to restart.

Run the tests (rules, edge cases, and a headless GUI test) and the benchmark:

```bash
python -m unittest discover -s tests
python run_experiments.py --depth 2 --markdown   # options: --memory N, --csv results.csv
```

## Project Structure

```text
main.py             # Entry point (launches the GUI)
game_engine.py      # Board state, legal moves, win detection
ai_agent.py         # Minimax and alpha-beta search, heuristics, bounded memory
gui.py              # Pygame game loop, input, difficulty settings
gui_renderer.py     # Drawing the board, pieces, and panels
run_experiments.py  # Minimax vs. alpha-beta benchmark
tests/              # unittest suites
```

## Team

| Member | Contributions |
| --- | --- |
| [@WesleyGoey](https://github.com/WesleyGoey) | Minimax agent with alpha-beta pruning, heuristic evaluation, Pygame board and reserve tray, difficulty presets, headless GUI test |
| [@Gee123a](https://github.com/Gee123a) | Engine and AI optimization, difficulty tuning, GUI simplification, alpha-beta benchmark, tests |
| [@nikiwoi](https://github.com/nikiwoi) | Board state and legal move rules, move ordering, mouse controls, entry point |
