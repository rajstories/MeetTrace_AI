"""Manual demo; never executed merely by importing this module."""
if __name__ == "__main__":
    from main import run_pipeline
    source = input("Local file or YouTube URL: ").strip()
    result = run_pipeline(source, language="auto")
    print(result["summary"])
