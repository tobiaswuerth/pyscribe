from pydantic import Base64Bytes, BaseModel, Field

from pyscribe.domain.formats import STORED
from pyscribe.domain.transcript import AudioStamp


class StoredWave(BaseModel):
    """What the player and the editor draw of a recording, kept to spare decoding its audio."""

    model_config = STORED

    audio: tuple[AudioStamp, ...]
    per_second: int
    loudest: float = Field(ge=0.0, le=1.0)
    peaks: Base64Bytes
    """A byte per peak, as a share of the loudest one: a quiet recording keeps its shape."""
