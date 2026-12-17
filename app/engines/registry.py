from typing import Dict, List, Optional

from app.engines.base import Base3DEngine
from app.engines.hunyuan3d import Hunyuan3DEngine
from app.engines.trellis import TrellisEngine
from app.engines.triposg import TripoSGEngine
from app.engines.triposr import TripoSREngine

_ENGINES: Dict[str, Base3DEngine] = {
    "trellis": TrellisEngine(),
    "hunyuan3d": Hunyuan3DEngine(),
    "triposg": TripoSGEngine(),
    "triposr": TripoSREngine(),
}


def get_engine(engine_id: str) -> Optional[Base3DEngine]:
    return _ENGINES.get(engine_id)


def list_engines() -> List[Dict[str, object]]:
    return [engine.info() for engine in _ENGINES.values()]
