from fastapi import FastAPI

app = FastAPI()


@app.get("/health")
async def health():
    return "chilling"


@app.get("/")
async def main():
    print("Hello from closetcanvas!")


if __name__ == "__main__":
    main()
