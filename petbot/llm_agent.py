import logging
import traceback
from datetime import datetime, timedelta
from typing import Dict, Optional
from petbot import CONFIG, PROMPTS
import requests
from petbot.data import now_iso8601_ms
import json
from petbot.api_calls import call_knowledge_base, call_general_current_information, call_current_time, call_current_datetime, \
 call_sensors, call_weather_api
import os

logger = logging.getLogger(__name__)
logger.level = logging.DEBUG

class OllamaAgent:
    def __init__(
        self,
        agent_id: str,
        client_id: str,
        client_lat_long: Optional[tuple] = None,
        client_city: Optional[str] = None,
        websocket=None,
        client_tts_mode: str = "off",
        agent_config: Optional[Dict] = None,
        prompt_dict: Optional[Dict] = None,
        logging_dir=None,
    ):
        self._agent_id = agent_id
        self._client_id = client_id
        self._client_lat_long = client_lat_long
        self._client_city = client_city
        self.websocket = websocket
        self._last_message_time = None
        self._client_tts_mode = client_tts_mode or "off"

        # TTS speakers and their ID and gender
        tts_speakers = [
            speaker
            for speaker in CONFIG.get("tts", {}).get("speakers", [])
            if isinstance(speaker, dict) and speaker.get("id") is not None
        ]
        self._server_tts_speaker_ids = {str(s["id"]) for s in tts_speakers}
        self._speaker_gender_by_id = {
            str(s["id"]): (
                str(s.get("gender", "male"))
                if str(s.get("gender", "male")) in {"male", "female"}
                else "male"
            )
            for s in tts_speakers
        }

        self._knowledge_base = None
        self._knowledge_base_source = "default (pacient.txt)"
        self._last_stream_first_token_time_iso = None
        self._load_default_knowledge_base()

        if agent_config is None:
            self._config = CONFIG["agents"][self.id]
        else:
            # TODO how to replicate the config based on only self.id
            self._config = agent_config

        if prompt_dict is None:
            self._prompts = PROMPTS
        else:
            self._prompts = prompt_dict

        # test that all used properties based on config work well
        logger.info(f"{self.ollama_url=}")
        logger.info(f"{self.model=}")
        sys_msg = self.get_prompt_template("first_message", "system").format()
        logger.info(f"{sys_msg=}")
        logger.info(f"{self.model_options=}")

        self.reinit_history()

    @property
    def first_message_to_llm_to_test_connection(self):
        res = (self.get_prompt_template("first_message", "prompt")
               .format(current_datetime=call_current_datetime(), client_id=self.client_id))
        return res

    @property
    def id(self):
        return self._agent_id

    @property
    def client_id(self):
        return self._client_id

    @property
    def last_message_time(self):
        return self._last_message_time

    @property
    def client_lat_long(self):
        return self._client_lat_long

    @property
    def client_city(self):
        return self._client_city

    @property
    def config(self):
        return self._config

    @property
    def ollama_url(self):
        return self._config["api_url"]

    @property
    def model(self):
        return self._config["model"]

    @property
    def prompts(self):
        return self._prompts

    @property
    def model_options(self):
        return self._config.get("model_options", {})

    @property
    def think(self):
        return self._config.get("think", False)

    @property
    def knowledge_base(self) -> str:
        return self._knowledge_base

    @property
    def knowledge_base_source(self) -> str:
        return self._knowledge_base_source

    @property
    def client_tts_mode(self) -> str:
        return self._client_tts_mode

    @property
    def selected_tts_speaker_id(self) -> Optional[str]:
        """Return speaker marker for logs: server id, local_browser, or None when disabled."""
        mode = str(self._client_tts_mode or "").strip()
        if not mode or mode == "off":
            return None
        if mode == "browser":
            return "local_browser"
        if mode in self._server_tts_speaker_ids:
            return mode
        return f"unknown_mode:{mode}"

    @property
    def active_tts_speaker_gender(self) -> str:
        mode = str(self._client_tts_mode or "").strip()

        # no TTS / browser TTS -> fallback
        if not mode or mode == "off" or mode == "browser":
            return "male"

        # server speaker selected
        if mode in self._server_tts_speaker_ids:
            return self._speaker_gender_by_id[mode]

        logger.error(f"TTS mode is {mode} which is ivalid option")
        return "male"

    @property
    def should_stream_final_text(self) -> bool:
        return self._client_tts_mode == "off"

    def update_client_tts_settings(
            self,
            tts_mode: Optional[str] = None,
    ):
        if tts_mode is not None:
            self._client_tts_mode = tts_mode or "off"

        logger.info(
            "Updated client TTS settings: mode=%s should_stream_final_text=%s",
            self._client_tts_mode,
            self.should_stream_final_text,
        )

    def get_prompt_template(self, prompt_category, prompt_name):
        if self.id in self.prompts[prompt_category].keys() and prompt_name in self.prompts[prompt_category][self.id].keys():
            prompt_obj = self.prompts[prompt_category][self.id][prompt_name]
        else:
            prompt_obj =  self.prompts[prompt_category]["default"][prompt_name]

        gender = self.active_tts_speaker_gender
        if gender == "female" and "female" in prompt_obj.keys():
            return prompt_obj["female"]
        else:
            return prompt_obj["base"]

    def reinit_history(self):
        content = self.get_prompt_template("first_message", "system").format()
        self._history = [{"role": "system", "content": content}]

    def react_user(self, usr_txt, direct=False):
        self._history.append({"role": "user", "content": '[' + call_current_time() + '] ' + usr_txt})
        if direct:
            self.send_intermediate_message("Připojuji se (může chvíli trvat)")
            sys_txt, non_corrected_sys_txt, stream_first_token_time_iso = self._query_ollama_directly()
            intent_info = "direct_response"
            timing_info = {
                "original_answer_ready": None,
                "stream_first_token_time": stream_first_token_time_iso,
            }
        else:
            sys_txt, non_corrected_sys_txt, intent_info, timing_info = self._query_ollama()
        self._history.append({"role": "assistant", "content": sys_txt})
        self._last_message_time = datetime.now()
        return sys_txt, non_corrected_sys_txt, intent_info, timing_info

    def _post_ollama_request(self, request_d, strip=False):
        response, response_json, system_reply = None, None, None
        stream = request_d.get("stream", False)
        self._last_stream_first_token_time_iso = None
        logmsg = f"Called {self.ollama_url} with {request_d}"
        try:
            #logger.debug(logmsg)
            response = requests.post(self.ollama_url, json=request_d, stream=True)

            if response.status_code != 200:
                error_msg = f"Error response {response.status_code}: {response.text}"
                logger.error(error_msg)
                return error_msg

            if stream:
                first_chunk = None
                full_content = ""
                for line in response.iter_lines():
                    if line:
                        try:
                            response_json = json.loads(line.decode('utf-8'))
                            if "error" in response_json:
                                return response_json

                            if "message" in response_json:
                                system_msg = response_json["message"]
                                assert system_msg["role"] == "assistant"
                                chunk = system_msg["content"]
                                full_content += chunk
                                if chunk and self._last_stream_first_token_time_iso is None:
                                    self._last_stream_first_token_time_iso = now_iso8601_ms()
                                if strip:
                                    if first_chunk is None:
                                        first_chunk = chunk.lstrip('\' \n`"')
                                        chunk = first_chunk
                                self.send_streamed_response_message(chunk)  # Send streamed chunk of message to WebSocket
                        except json.JSONDecodeError:
                            logger.error(f"Invalid JSON chunk received: {line}")
                if strip:
                    # As we don't have any way to know which chunk will be last (we know which JSON response is last,
                    # but the last one doesn't contain any message anymore) we can only right strip the whole message.
                    return full_content.strip('\' \n`"')
                return full_content
            else:
                response_json = response.json()
                if "error" in response_json:
                    return response_json

                assert response_json["done"] is True, "We set non-streaming mode"
                system_msg = response_json["message"]
                assert system_msg["role"] == "assistant"
                return system_msg["content"]
        except Exception as e:
            logger.error(
                f"{logmsg}\n\n and received\n\t{system_reply=}\n\t{response_json=}\nbefore the error:{e}"
            )
            traceback.print_exc()
            return f"Error for {logmsg}"

    def _query_ollama_directly(self):
        request_d = {
            "model": self.model,
            "messages": self._history,
            "stream": self.should_stream_final_text,
            "options": self.model_options,
            "think": self.think,
        }
        reply = self._post_ollama_request(request_d)
        return reply, None, self._last_stream_first_token_time_iso

    def _classify_intent(self, relevant_context):
        system_msg = self.get_prompt_template("classify_intent", "system").format()
        prompt = (self.get_prompt_template("classify_intent", "prompt")
                  .format(current_datetime=call_current_datetime(), client_id=self.client_id,
                          relevant_context=relevant_context, last_message=self._history[-1]["content"]))

        temp_history = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": prompt}
        ]
        clasification_request_options = {"temperature": 0.0, "top_k": 1, "top_p": 0.5, "seed": self.model_options["seed"]}
        logger.debug("Classification:")
        logger.debug(f'"system": {system_msg}')
        logger.debug(f'"user": {prompt}')
        request_1 = {
            "model": self.model,
            "messages": temp_history,
            "stream": False,
            "options": clasification_request_options,
            "think": self.think,
        }
        classification = self._post_ollama_request(request_1)
        temp_history.append({"role": "assistant", "content": classification})
        logger.debug(f'"assistant": {classification}')

        if "A" in classification:
            option = ["call_knowledge_base"]
        elif "B" in classification:
            option = ["call_general_current_information"]
            general_current_information_prompt = self.get_prompt_template("classify_intent", "call_general_current_information").format()
            temp_history.append(
                {'role': 'user',
                 'content': general_current_information_prompt})
            logger.debug(f"'user': {general_current_information_prompt}")
            request_2 = {
                "model": self.model,
                "messages": temp_history,
                "stream": False,
                "options": clasification_request_options,
                "think": self.think,
            }
            query = self._post_ollama_request(request_2).strip()
            option.append(query)
            temp_history.append({'role': 'assistant', 'content': query})
            logger.debug(f"'assistant': {query}")
        elif "C" in classification:
            option = ["call_weather"]
            call_weather_prompt = self.get_prompt_template("classify_intent", "call_weather").format()
            temp_history.append(
                {'role': 'user',
                 'content': call_weather_prompt})
            logger.debug(f"'user': {call_weather_prompt}")
            request_2 =  {
                "model": self.model,
                "messages": temp_history,
                "stream": False,
                "options": clasification_request_options,
                "think": self.think,
            }
            city = self._post_ollama_request(request_2)
            option.append(city)
            temp_history.append({'role': 'assistant', 'content': city})
            logger.debug(f"'assistant': {city}")
        elif "D" in classification:
            option = ["call_sensors"]
        elif "F" in classification:
            option = ["think"]
        else:  # if "E" in classification:
            option = [""]

        return temp_history, option

    def _generate_reply(self, temp_history, api_reply, just_think=False):
        if just_think:
            user_msg = self.get_prompt_template("generate_reply", "think").format()
            options = {"num_predict": self.model_options["num_predict"], "temperature": 0.0, "top_k": 1, "top_p": 0.5, "seed": self.model_options["seed"]}
        else:
            user_msg = self.get_prompt_template("generate_reply", "prompt").format(api_reply=api_reply)
            options = self.model_options

        temp_history.append({"role": "user", "content": user_msg})

        request_2 = {
            "model": self.model,
            "messages": temp_history,
            "stream": False,
            "options": options,
            "think": self.think,
        }
        answer = self._post_ollama_request(request_2)
        temp_history.append({"role": "assistant", "content": answer})
        return answer

    def _correct_answer(self, temp_history, api_reply, original_question, just_think=False):
        corrector_history = []

        if just_think:
            system_msg = self.get_prompt_template("correct_answer", "system_think").format()
        else:
            system_msg = self.get_prompt_template("correct_answer", "system").format()
        corrector_history.append({"role": "system", "content": system_msg})
        logger.debug(f'"system": {system_msg}')

        ai_generated_reply = temp_history[-1]["content"]
        if just_think:
            self.send_intermediate_message("Promýšlím problém do hloubky")
            user_msg = (self.get_prompt_template("correct_answer", "prompt_think")
                        .format(original_question=original_question, ai_generated_reply=ai_generated_reply))
        else:
            user_msg = (self.get_prompt_template("correct_answer", "prompt")
                        .format(api_reply=api_reply, original_question=original_question, ai_generated_reply=ai_generated_reply))
        corrector_history.append({"role": "user", "content": user_msg})
        logger.debug(f'"user": {user_msg}')

        correct_answer_request_options = {"num_predict": self.model_options["num_predict"], "temperature": 0.0, "top_k": 1, "top_p": 0.5,
                                         "seed": self.model_options["seed"]}
        request_3 = {
            "model": self.model,
            "messages": corrector_history,
            "stream": False,
            "options": correct_answer_request_options,
            "think": self.think,
        }
        answ = self._post_ollama_request(request_3, strip=True)
        corrector_history.append({"role": "assistant", "content": answ})
        logger.debug(f'"assistant": {answ}')

        # if answer is at most 6 characters and contain "S", then the original answer was ok, and return it.
        if len(answ) <= 6 and "s" in answ.lower():
            return ai_generated_reply

        self.send_intermediate_message("Ladím finální odpověď")
        if not just_think:
            user_msg_flaw_description = self.get_prompt_template("correct_answer", "flaw_description")
            corrector_history.append({"role": "user", "content": user_msg_flaw_description})
            logger.debug(f'"user": {user_msg_flaw_description}')
            request_3_5 = {
                "model": self.model,
                "messages": corrector_history,
                "stream": False,
                "options": correct_answer_request_options,
                "think": self.think,
            }
            maybe_final_answ = self._post_ollama_request(request_3_5, strip=True)
            temp_history.append({"role": "assistant", "content": maybe_final_answ})
            logger.debug(f'"assistant": {maybe_final_answ}')
            logger.debug("----------------------------------------------------")
            if "FINAL:" in maybe_final_answ:
                return maybe_final_answ.split("FINAL:")[1].strip("*").strip().strip('"').strip("'")

        if not just_think:
            # for not just_think this is just a fallback if the LLM doesn't write "FINAL:" in its answer.
            user_msg_final_answer = self.get_prompt_template("correct_answer", "final_answer")
        else:
            user_msg_final_answer = self.get_prompt_template("correct_answer", "final_answer_think")

        corrector_history.append({"role": "user", "content": user_msg_final_answer})
        logger.debug(f'"user": {user_msg_final_answer}')
        request_4 = {
            "model": self.model,
            "messages": corrector_history,
            "stream": self.should_stream_final_text,
            "options": correct_answer_request_options,
            "think": self.think,
        }
        final_answ = self._post_ollama_request(request_4, strip=True)
        temp_history.append({"role": "assistant", "content": final_answ})
        logger.debug(f'"assistant": {final_answ}')
        logger.debug("----------------------------------------------------")
        return final_answ


    def _query_ollama(self):
        self.send_intermediate_message("Přemýšlím")

        # create possible message context
        # first message is system message, second is "connection_moderator" dummy message - they shouldn't be relevant at all
        cleared_history = self._history[2:]
        # get last up to 9 messages that might be relevant
        possibly_relevant_context = cleared_history[-9:]
        # but if the last reply existed and was before more than 5 minutes ago, get only the last user message
        if self.last_message_time and (datetime.now() - self.last_message_time) > timedelta(minutes=5):
            possibly_relevant_context = possibly_relevant_context[-1:]

        # x = number of previous messages omitted from cleared_history
        x = max(0, len(cleared_history) - len(possibly_relevant_context))

        str_possibly_relevant_context = f"[{x} previous messages]\n" if x > 0 else ""
        for message in possibly_relevant_context:
            if message["role"] == "assistant":
                curr_role = "Petbot"
            else:  # message["role"] == "user":
                curr_role = self.client_id
            str_possibly_relevant_context += curr_role + ': "' + message["content"].strip() + '"\n'

        temp_history, intent = self._classify_intent(str_possibly_relevant_context)

        if intent[0] == "":
            sys_txt, non_corrected_sys_txt, stream_first_token_time_iso = self._query_ollama_directly()
            timing_info = {
                "original_answer_ready": None,
                "stream_first_token_time": stream_first_token_time_iso,
            }
            return sys_txt, non_corrected_sys_txt, "direct_response", timing_info

        api_reply = None
        # else call api
        if intent[0] == "call_knowledge_base":
            self.send_intermediate_message("Přistupuji k bázi znalostí")
            api_reply = call_knowledge_base(self.client_id, self.knowledge_base)
        elif intent[0] == "call_general_current_information":
            self.send_intermediate_message("Vyhledávám na internetu")
            api_reply = call_general_current_information(intent[1])
        elif intent[0] == "call_weather":
            self.send_intermediate_message("Volám předpověď počasí")
            if "local" in intent[1]:
                city = self.client_city
                lat_long = self.client_lat_long
            else:
                city = intent[1]
                lat_long = None
            api_reply = call_weather_api(city, lat_long)
        elif intent[0] == "call_sensors":
            self.send_intermediate_message("Získávám data z čidel")
            api_reply = call_sensors()


        if intent[0] == "think":
            self.send_intermediate_message("Přemýšlím")
        else:
            logger.debug(f"API reply: {api_reply}")
            self.send_intermediate_message("Tvořím koncept odpovědi")

        generated_reply = self._generate_reply(temp_history, api_reply, just_think=(intent[0] == "think"))
        generated_reply_received_time = now_iso8601_ms()

        logger.debug(f"Generated reply: {generated_reply}")
        logger.debug("----------------------------------------------------")


        corrected_reply = self._correct_answer(temp_history, api_reply, str_possibly_relevant_context, just_think=(intent[0] == "think"))

        intent_info = intent[0]
        timing_info = {
            "original_answer_ready": generated_reply_received_time,
            "stream_first_token_time": self._last_stream_first_token_time_iso,
        }
        return corrected_reply, generated_reply, intent_info, timing_info

    def proactive_message(self): ...

    def run(self): ...

    def send_intermediate_message(self, message):
        """Send an intermediate status update to the WebSocket."""
        intermediate_msg = {
            "role": "system",
            "type": "intermediate",
            "txt": message,
            "timestamp": now_iso8601_ms()
        }
        # Use the WebSocket server to send this message
        if self.websocket is not None:
            self.websocket.send(json.dumps(intermediate_msg))

    def send_streamed_response_message(self, partial_content):
        """Send a chunk of the streamed message to the WebSocket."""
        streamed_chunk_msg = {
            "role": "assistant",
            "type": "stream",
            "txt": partial_content,
            "timestamp": now_iso8601_ms()
        }
        # Use the WebSocket server to send this message
        if self.websocket is not None:
            self.websocket.send(json.dumps(streamed_chunk_msg))

    def _load_default_knowledge_base(self):
        """Load the default knowledge base from pacient.txt"""
        try:
            pacient_path = os.path.join(os.path.dirname(__file__), "pacient.txt")
            with open(pacient_path, "r", encoding="utf-8") as f:
                self._knowledge_base = f.read()
            self._knowledge_base_source = "default (pacient.txt)"
        except Exception as e:
            logger.error(f"Failed to load default knowledge base: {e}")
            self._knowledge_base = ""

    def set_custom_knowledge_base(self, content: str, source_name: str = "custom"):
        """Set a custom knowledge base from user input"""
        self._knowledge_base = content
        self._knowledge_base_source = source_name
        logger.info(f"Custom knowledge base set: {source_name}")

    def reset_knowledge_base(self):
        """Reset to default knowledge base"""
        self._load_default_knowledge_base()

    def get_knowledge_base_info(self) -> dict:
        """Return info about current knowledge base for frontend"""
        return {
            "source": self._knowledge_base_source,
            "length": len(self._knowledge_base) if self._knowledge_base else 0,
            "preview": self._knowledge_base[:200] + "..." if self._knowledge_base and len(
                self._knowledge_base) > 200 else self._knowledge_base
        }