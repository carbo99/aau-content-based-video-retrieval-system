"""
DRES (Distributed Retrieval Evaluation Server) client.
Generated from OpenAPI spec: https://github.com/dres-dev/DRES/blob/master/doc/oas-client.json
"""

import requests
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)

DRES_BASE = "https://vbs.videobrowsing.org"
EVALUATION_ID = "IVADL2026"
MEDIA_COLLECTION = "IVADL"


@dataclass
class ApiClientAnswer:
    mediaItem: str          # video_id (no extension)
    start: int              # start time ms
    end: int                # end time ms
    collection: str = MEDIA_COLLECTION
    text: str = None


class DRESClient:
    def __init__(self, base_url: str = DRES_BASE):
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()
        self.session_token = None
        self.evaluation_id = None

    def login(self, username: str, password: str) -> bool:
        url = f"{self.base_url}/api/v2/login"
        try:
            resp = self.session.post(url, json={"username": username, "password": password},
                                     timeout=10)
            resp.raise_for_status()
            data = resp.json()
            self.session_token = (data.get("sessionId") or data.get("sessionToken")
                                  or data.get("token"))
            if self.session_token:
                # DRES uses the session cookie (set automatically by requests.Session)
                # AND accepts the session id as a query param on some endpoints.
                logger.info(f"DRES login OK. Session: {self.session_token[:16]}...")
                return True
            logger.error(f"Login response missing session id: {data}")
            return False
        except Exception as e:
            logger.error(f"DRES login failed: {e}")
            return False

    def logout(self):
        try:
            self.session.get(f"{self.base_url}/api/v2/logout", timeout=5)
        except Exception:
            pass

    def list_evaluations(self) -> list[dict]:
        try:
            resp = self.session.get(
                f"{self.base_url}/api/v2/client/evaluation/list",
                params={"session": self.session_token}, timeout=10
            )
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            logger.error(f"list_evaluations failed: {e}")
            return []

    def get_active_evaluation(self) -> str | None:
        evals = self.list_evaluations()
        if not evals:
            return None
        # Prefer the evaluation that has a currently running task
        for ev in evals:
            eid = ev.get("id")
            try:
                resp = self.session.get(
                    f"{self.base_url}/api/v2/client/evaluation/currentTask/{eid}",
                    params={"session": self.session_token}, timeout=5
                )
                if resp.ok and resp.text and resp.text != "null":
                    self.evaluation_id = eid
                    logger.info(f"Active evaluation with running task: {eid}")
                    return eid
            except Exception:
                pass
        # Fallback: first active one
        self.evaluation_id = evals[0].get("id")
        return self.evaluation_id

    def get_current_task(self) -> dict | None:
        if not self.evaluation_id:
            self.get_active_evaluation()
        if not self.evaluation_id:
            return None
        try:
            resp = self.session.get(
                f"{self.base_url}/api/v2/client/evaluation/currentTask/{self.evaluation_id}",
                params={"session": self.session_token}, timeout=10
            )
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            logger.error(f"get_current_task failed: {e}")
            return None

    def submit(self, video_id: str = None, start_ms: int = None, end_ms: int = None,
               text: str = None, task_name: str = None, evaluation_id: str = None) -> dict:
        """
        Submit an answer to DRES. Supports the three answer shapes from the OAS spec:
          A) text only          -> VQA / text-answer tasks
          B) mediaItemName only -> "which item" tasks (no specific timestamp)
          C) mediaItemName + start/end -> classic KIS temporal submission
        Only the fields that are provided are included in the answer payload.
        """
        # Use manually set evaluation_id if available, otherwise auto-detect
        eid = evaluation_id or self.evaluation_id or self.get_active_evaluation() or EVALUATION_ID
        url = f"{self.base_url}/api/v2/submit/{eid}"

        answer: dict = {}
        if text:
            answer["text"] = text
        if video_id:
            answer["mediaItemName"] = video_id
        if start_ms is not None and end_ms is not None:
            answer["start"] = start_ms
            answer["end"] = end_ms if end_ms != start_ms else start_ms + 1000

        if not answer:
            return {"ok": False, "error": "Nothing to submit: provide text and/or video_id."}

        payload = {"answerSets": [{"answers": [answer]}]}
        try:
            resp = self.session.post(url, json=payload,
                                     params={"session": self.session_token},
                                     timeout=10)
            resp.raise_for_status()
            result = resp.json()
            logger.info(f"Submit result: {result}")
            return {"ok": True, "data": result}
        except requests.HTTPError as e:
            logger.error(f"Submit HTTP error {e.response.status_code}: {e.response.text}")
            return {"ok": False, "error": e.response.text, "status": e.response.status_code}
        except Exception as e:
            logger.error(f"Submit failed: {e}")
            return {"ok": False, "error": str(e)}

    def get_submission_info(self, evaluation_id: str = None) -> dict | None:
        eid = evaluation_id or self.evaluation_id
        if not eid:
            return None
        try:
            resp = self.session.get(
                f"{self.base_url}/api/v2/client/evaluation/{eid}/submission/info",
                timeout=10
            )
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            logger.error(f"get_submission_info failed: {e}")
            return None
