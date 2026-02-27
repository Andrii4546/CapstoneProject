def main():
    """Run the Streamlit UI."""
    import subprocess
    import sys
    subprocess.run([sys.executable, "-m", "streamlit", "run", "app/ui.py", *sys.argv[1:]], check=True)


if __name__ == "__main__":
    main()
