import time
import uuid
from typing import Any, Dict, List, Optional, Union

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.agent import GaiaAgent


class Message(BaseModel):
    role: str = Field(..., description="The role of the message author")
    content: Union[str, List[Dict[str, Any]]] = Field(
        ..., description="The message content"
    )


class ChatCompletionRequest(BaseModel):
    model: str = Field(default="gaia-agent", description="The model to use")
    messages: List[Message] = Field(
        ..., description="List of messages in the conversation"
    )
    temperature: Optional[float] = Field(default=0.7, ge=0, le=2)
    max_tokens: Optional[int] = Field(default=None, gt=0)
    stream: Optional[bool] = Field(default=False)

    # GAIA-specific fields
    file_name: Optional[str] = Field(
        default="", description="Name of the file to process"
    )
    file_url: Optional[str] = Field(
        default="", description="URL of the file to process"
    )


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class Choice(BaseModel):
    index: int
    message: Message
    finish_reason: str


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[Choice]
    usage: Usage


class StreamChoice(BaseModel):
    index: int
    delta: Dict[str, Any]
    finish_reason: Optional[str] = None


class ChatCompletionStreamResponse(BaseModel):
    id: str
    object: str = "chat.completion.chunk"
    created: int
    model: str
    choices: List[StreamChoice]


class ErrorResponse(BaseModel):
    error: Dict[str, Any]


class OpenAICompatibleAPI:
    def __init__(self):
        self.app = FastAPI(
            title="GAIA Agent OpenAI API",
            description="OpenAI-compatible API for GAIA Agent",
            version="1.0.0",
        )
        self.agent = GaiaAgent()
        self._setup_routes()

    def _setup_routes(self):
        @self.app.get("/v1/models")
        async def list_models():
            return {
                "object": "list",
                "data": [
                    {
                        "id": "gaia-agent",
                        "object": "model",
                        "created": int(time.time()),
                        "owned_by": "gaia",
                    }
                ],
            }

        @self.app.post(
            "/v1/chat/completions",
            response_model=Union[ChatCompletionResponse, ChatCompletionStreamResponse],
        )
        async def create_chat_completion(request: ChatCompletionRequest):
            try:
                # Extract the question from the last user message
                question = ""
                for message in reversed(request.messages):
                    if message.role == "user":
                        if isinstance(message.content, str):
                            question = message.content
                        elif isinstance(message.content, list):
                            # Handle multimodal content
                            text_parts = [
                                part.get("text", "")
                                for part in message.content
                                if part.get("type") == "text"
                            ]
                            question = " ".join(text_parts)
                        break

                if not question:
                    raise HTTPException(status_code=400, detail="No user message found")

                # Run the GAIA agent
                response = self.agent.run(
                    question=question,
                    file_name=request.file_name or "",
                    file_url=request.file_url or "",
                )

                if response is None:
                    response = "I apologize, but I couldn't generate a response for your question."

                response_id = f"chatcmpl-{uuid.uuid4().hex[:29]}"
                created_time = int(time.time())

                if request.stream:
                    # For streaming, we'll return a single chunk with the complete response
                    return ChatCompletionStreamResponse(
                        id=response_id,
                        created=created_time,
                        model=request.model,
                        choices=[
                            StreamChoice(
                                index=0,
                                delta={"role": "assistant", "content": str(response)},
                                finish_reason="stop",
                            )
                        ],
                    )
                else:
                    # Non-streaming response
                    return ChatCompletionResponse(
                        id=response_id,
                        created=created_time,
                        model=request.model,
                        choices=[
                            Choice(
                                index=0,
                                message=Message(
                                    role="assistant", content=str(response)
                                ),
                                finish_reason="stop",
                            )
                        ],
                        usage=Usage(
                            prompt_tokens=len(question.split()),  # Rough estimate
                            completion_tokens=len(
                                str(response).split()
                            ),  # Rough estimate
                            total_tokens=len(question.split())
                            + len(str(response).split()),
                        ),
                    )

            except Exception as e:
                raise HTTPException(
                    status_code=500, detail=f"Internal server error: {str(e)}"
                )

        @self.app.get("/health")
        async def health_check():
            return {"status": "healthy"}

    def get_app(self) -> FastAPI:
        return self.app


def create_app() -> FastAPI:
    api = OpenAICompatibleAPI()
    return api.get_app()


if __name__ == "__main__":
    import uvicorn

    app = create_app()
    uvicorn.run(app, host="0.0.0.0", port=8000)
