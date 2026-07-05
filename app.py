from dotenv import load_dotenv
load_dotenv()

from academic_assistant import create_app

app = create_app()


if __name__ == "__main__":
    app.run(debug=True)
