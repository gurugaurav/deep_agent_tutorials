from arize.otel import register
from dotenv import load_dotenv
import os
from openinference.instrumentation.google_genai import GoogleGenAIInstrumentor
from openinference.instrumentation.langchain import LangChainInstrumentor

load_dotenv()

tracer_provider = register(
    project_name="tutorial",
    auto_instrument=True,
    endpoint="https://otlp.arize.com/v1/traces",
    headers={
        "api_key": os.environ["ARIZE_API_KEY"],
        "space_id": os.environ["ARIZE_SPACE_ID"],
    },
)

