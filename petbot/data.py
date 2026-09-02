import json
import socket
from datetime import datetime
from subprocess import DEVNULL, PIPE, run


from petbot import CONFIG, GIT_ROOT_DIR


SCHEMA_VERSION = "4"


def now_ymd_hms():
    return datetime.now().strftime("%y%m%d.%H%M%S")


def now_iso8601_ms():
    # Keep millisecond precision for human-readable technical details and logs.
    return datetime.now().isoformat(timespec="milliseconds")


def get_git_commit():
    return (
        run(
            ["git", "rev-parse", "--short", "HEAD"],
            check=True,
            stdout=PIPE,
            stderr=DEVNULL,
        )
        .stdout.decode()
        .rstrip("\n")
        .strip()
    )


def is_dirty_commit():
    return 0 < len(
        run(
            ["git", "diff", "--shortstat"],
            check=True,
            stdout=PIPE,
            stderr=DEVNULL,
        )
        .stdout.decode()
        .rstrip("\n")
        .strip()
    )


def commit_str():
    git_sha = get_git_commit()
    return git_sha + ".dirty" if is_dirty_commit() else git_sha + ".clean"


class ConversationLogger:
    def __init__(self, llm_agent, client_id):
        self._llm_agent = llm_agent
        self._agent_class = type(llm_agent)
        self._agent_id = llm_agent.id
        self._agent_config = llm_agent.config
        self._created = now_ymd_hms()
        self._hostname = socket.gethostname()
        self._client_id = client_id

        self._log_path_template = (
            str((GIT_ROOT_DIR / CONFIG["log_dir"]).absolute())
            + "/{client_id}_"
            + f"{self._created}.jsonl"
        )

        self._git_commit = commit_str()

    @property
    def log_path(self):
        assert self.client_id is not None
        return self._log_path_template.format(client_id=self.client_id)

    @property
    def client_id(self):
        return self._client_id

    @property
    def agent_info(self):
        msg = {
            "role": "agent_info",
            "id": self._agent_id,
            "class": str(self._agent_class),
            "config": self._agent_config,
            "created": self._created,
            "hostname": self._hostname,
            "commit": self._git_commit,
            "schema_version": SCHEMA_VERSION,
        }
        return msg

    def _selected_speaker_id(self):
        return getattr(self._llm_agent, "selected_tts_speaker_id", None)

    def first_lllm_testing_message(self, message_to_llm, llm_reply, promt_time):
        m1 = {
            "role": "connection_moderator",
            "txt": message_to_llm,
            "schema_version": SCHEMA_VERSION,
        }
        m2 = {
            "role": "assistant",
            "agentid": self._agent_id,
            "txt": llm_reply,
            "prompted": promt_time,
            "sent": now_iso8601_ms(),
            "selected_speaker": self._selected_speaker_id(),
            "schema_version": SCHEMA_VERSION,
        }
        with open(self.log_path, "a", encoding="utf8") as w:
            # first save the agent_info which
            #    is known since this object instantiation
            #    but only now we know that connection to the user and LLM works fine
            w.write(json.dumps(self.agent_info, ensure_ascii=False) + "\n")
            # Log the automatic LLM "prompt" in the conversation
            # and the LLM reply
            w.write(json.dumps(m1, ensure_ascii=False) + "\n")
            w.write(json.dumps(m2, ensure_ascii=False) + "\n")
        return m1, m2

    def parse_user(self, message):
        m = json.loads(message)
        logmsg = (
            """Expected message format {'usr': {'txt': 'asr transcription'}}..

        Typically with more fields like
        {'usr':
            {'txt': 'asr transcription',
             'asr': 'whisperXY', 'audio_rec': 'client3_123.wav'},
          'time': 123.49,
          'clientid': 'xyz',

        }
        """
            + f"-----but got----- \n\n{m}"
        )
        assert isinstance(m, dict) and "usr" in m and "txt" in m["usr"], logmsg
        usr_txt = m["usr"]["txt"]

        assert m["clientid"] == self.client_id, f"{m['clientid']=} vs {self.client_id=}"

        # Normalize protocol metadata for easier downstream filtering and joins.
        if "received" not in m:
            m["received"] = now_iso8601_ms()
        m["schema_version"] = SCHEMA_VERSION

        with open(self.log_path, "a", encoding="utf8") as w:
            w.write(json.dumps(m, ensure_ascii=False) + "\n")
        return usr_txt

    def sys_message(
        self,
        sys_message,
        non_corrected_sys_txt,
        prompt_time,
        intent_info,
        generated_reply_received_time,
        duration_s=None,
        time_to_answer_stream_s=None,
        sent_time_iso=None,
    ):
        m = {
            "role": "assistant",
            "agentid": self._agent_id,
            "intent": intent_info,
            "txt_before_correction": non_corrected_sys_txt,
            "txt": sys_message,
            "prompted": prompt_time,
            "original_answer_ready": generated_reply_received_time,
            "sent": sent_time_iso or now_iso8601_ms(),
        }
        if duration_s is not None:
            m["duration_s"] = round(float(duration_s), 3)
        if time_to_answer_stream_s is not None:
            m["time_to_answer_stream_s"] = round(float(time_to_answer_stream_s), 3)
        m["selected_speaker"] = self._selected_speaker_id()
        m["schema_version"] = SCHEMA_VERSION

        with open(self.log_path, "a", encoding="utf8") as w:
            w.write(json.dumps(m, ensure_ascii=False) + "\n")
        return m
