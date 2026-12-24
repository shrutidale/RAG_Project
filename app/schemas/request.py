from pydantic import BaseModel, Field

class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)

class IngestRequest(BaseModel):
    file_name: str = Field(min_length=1, max_length=255)
