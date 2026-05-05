from ui.app import create_app

app = create_app()
server = app.server  # utile si tu déploies (gunicorn, etc.)

if __name__ == "__main__":
    app.run(debug=False)
