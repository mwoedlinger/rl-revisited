"""Cover: random letters that settle into the title (option 1 in cover_options.py)."""

from pathlib import Path

from cover_options import write


def main() -> None:
    write("1_convergence", Path(__file__).parent / "assets" / "cover.png")


if __name__ == "__main__":
    main()
