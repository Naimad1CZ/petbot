import re
from typing import List, Optional, Tuple

from ufal.morphodita import Tagger, Forms, TaggedLemmas, TaggedLemmasForms


class CzechTextNormalizer:
    # Dash variants commonly seen in user text (ASCII hyphen, en/em dash, minus sign, non-breaking hyphen).
    RANGE_DASHES = {"-", "–", "—", "−", "‑"}
    TOKEN_RE = re.compile(
        r"\d{1,2}:\d{2}(?::\d{2})?|\d+\.|\d+(?:[.,]\d+)?|°[CF]?|[^\W\d_]+(?:-[^\W\d_]+)*|[^\w\s]",
        re.UNICODE,
    )
    TIME_TOKEN_RE = re.compile(r"^\d{1,2}:\d{2}(?::\d{2})?$")
    GROUPED_NUMBER_RE = re.compile(r"(?<!\d)\d{1,3}(?:[ \u00A0\u202F]\d{3})+(?!\d)")
    ORDINAL_TOKEN_RE = re.compile(r"^\d+\.$")
    NUMBER_TOKEN_RE = re.compile(r"^\d+(?:[.,]\d+)?$")
    NEEDS_NORMALIZATION_RE = re.compile(
        # Fast precheck: run heavy token/tag pipeline only when we see likely-normalizable patterns.
        r"\b\d{1,2}:\d{2}(?::\d{2})?\b|\b\d+\.(?!\d)|°|(?<!\d)\d{1,3}(?:[ \u00A0\u202F]\d{3})+(?!\d)|(?<!\S)[\-−–—]\d+(?:[.,]\d+)?|(?<![<>=!])=(?![=])"
    )
    SIGNED_NUMBER_IN_TEXT_RE = re.compile(r"(?<!\S)([\-−–—])(\d+(?:[.,]\d+)?)")

    MONTHS_GENITIVE = {
        "ledna", "února", "března", "dubna", "května", "června",
        "července", "srpna", "září", "října", "listopadu", "prosince"
    }

    TIME_DIGIT_WORDS = {
        0: "nula",
        1: "jedna",
        2: "dva",
        3: "tři",
        4: "čtyři",
        5: "pět",
        6: "šest",
        7: "sedm",
        8: "osm",
        9: "devět",
    }

    ORD_LEMMAS_1_19 = {
        0: "nultý",
        1: "první",
        2: "druhý",
        3: "třetí",
        4: "čtvrtý",
        5: "pátý",
        6: "šestý",
        7: "sedmý",
        8: "osmý",
        9: "devátý",
        10: "desátý",
        11: "jedenáctý",
        12: "dvanáctý",
        13: "třináctý",
        14: "čtrnáctý",
        15: "patnáctý",
        16: "šestnáctý",
        17: "sedmnáctý",
        18: "osmnáctý",
        19: "devatenáctý",
    }

    ORD_TENS = {
        20: "dvacátý",
        30: "třicátý",
        40: "čtyřicátý",
        50: "padesátý",
        60: "šedesátý",
        70: "sedmdesátý",
        80: "osmdesátý",
        90: "devadesátý",
    }

    ORD_HUNDREDS = {
        100: "stý",
        200: "dvoustý",
        300: "třístý",
        400: "čtyřstý",
        500: "pětistý",
        600: "šestistý",
        700: "sedmistý",
        800: "osmistý",
        900: "devítistý",
    }

    CARD_UNITS = {
        0: "nula",
        1: "jeden",
        2: "dva",
        3: "tři",
        4: "čtyři",
        5: "pět",
        6: "šest",
        7: "sedm",
        8: "osm",
        9: "devět",
    }

    CARD_TEENS = {
        10: "deset",
        11: "jedenáct",
        12: "dvanáct",
        13: "třináct",
        14: "čtrnáct",
        15: "patnáct",
        16: "šestnáct",
        17: "sedmnáct",
        18: "osmnáct",
        19: "devatenáct",
    }

    CARD_TENS = {
        20: "dvacet",
        30: "třicet",
        40: "čtyřicet",
        50: "padesát",
        60: "šedesát",
        70: "sedmdesát",
        80: "osmdesát",
        90: "devadesát",
    }

    CARD_HUNDREDS = {
        100: "sto",
        200: "dvě stě",
        300: "tři sta",
        400: "čtyři sta",
        500: "pět set",
        600: "šest set",
        700: "sedm set",
        800: "osm set",
        900: "devět set",
    }

    def __init__(self, tagger_model_path: str):
        self.tagger = Tagger.load(tagger_model_path)
        if not self.tagger:
            raise RuntimeError(f"Cannot load MorphoDiTa tagger from: {tagger_model_path}")

        self.morpho = self.tagger.getMorpho()
        if not self.morpho:
            raise RuntimeError("Tagger has no morphological dictionary attached.")

    def needs_normalization(self, text: str) -> bool:
        """
        Cheap precheck before tokenization/tagging.
        """
        return bool(self.NEEDS_NORMALIZATION_RE.search(text))

    def _normalize_grouped_numbers(self, text: str) -> str:
        def repl(match: re.Match) -> str:
            token = match.group(0)
            if isinstance(token, bytes):
                token = token.decode("utf-8", errors="ignore")
            return re.sub(r"[ \u00A0\u202F]", "", token)

        return self.GROUPED_NUMBER_RE.sub(repl, text)

    def _normalize_times(self, tokens: List[str]) -> List[str]:
        out = []

        for tok in tokens:
            if self.TIME_TOKEN_RE.match(tok):
                out.append(self._expand_time_expression(tok))
            else:
                out.append(tok)

        return out

    def _expand_time_expression(self, time_str: str) -> str:
        parts = time_str.split(":")
        if len(parts) == 2:
            hour_str, minute_str = parts
            hour = int(hour_str)
            minute = int(minute_str)

            hour_words = self._int_to_words(hour)

            # Preserve leading-zero minute pronunciation:
            # 13:00 -> "třináct nula nula"
            # 13:05 -> "třináct nula pět"
            if minute_str[0] == "0":
                minute_words = (
                    f"{self.TIME_DIGIT_WORDS[int(minute_str[0])]} "
                    f"{self.TIME_DIGIT_WORDS[int(minute_str[1])]}"
                )
            else:
                minute_words = self._int_to_words(minute)

            return f"{hour_words} {minute_words}"

        # HH:MM:SS is common in sports times (e.g. 2:01:52) and must be
        # treated as a single time token to avoid converting trailing seconds
        # to an ordinal (e.g. "52." -> "padesátý druhý").
        if len(parts) == 3:
            hour_str, minute_str, second_str = parts
            hour_words = self._int_to_words(int(hour_str))

            if minute_str[0] == "0":
                minute_words = (
                    f"{self.TIME_DIGIT_WORDS[int(minute_str[0])]} "
                    f"{self.TIME_DIGIT_WORDS[int(minute_str[1])]}"
                )
            else:
                minute_words = self._int_to_words(int(minute_str))

            if second_str[0] == "0":
                second_words = (
                    f"{self.TIME_DIGIT_WORDS[int(second_str[0])]} "
                    f"{self.TIME_DIGIT_WORDS[int(second_str[1])]}"
                )
            else:
                second_words = self._int_to_words(int(second_str))

            return f"{hour_words} {minute_words} {second_words}"

        return time_str

    def normalize_text(self, text: str) -> str:
        """
        Normalizes only if something likely needs normalization.
        """
        if not self.needs_normalization(text):
            return text

        text = self._normalize_grouped_numbers(text)
        # Apply lightweight text-level rewrites before token-level normalization.
        text = self._normalize_standalone_signed_numbers(text)
        text = self._normalize_equals_sign(text)

        tokens = self.TOKEN_RE.findall(text)
        if not tokens:
            return text

        # Times can be normalized without MorphoDiTa.
        if any(self.TIME_TOKEN_RE.match(tok) for tok in tokens):
            tokens = self._normalize_times(tokens)

        # Degree replacement can be done without MorphoDiTa.
        if any("°" in tok for tok in tokens):
            tokens = self._normalize_degrees(tokens)

        # Ordinals need contextual morphology, so only tag if any remain.
        if any(self.ORDINAL_TOKEN_RE.match(tok) for tok in tokens):
            tags = self._tag_tokens(tokens)
            tokens = self._normalize_ordinals(tokens, tags)

        return self._detokenize(tokens)

    @staticmethod
    def _normalize_equals_sign(text: str) -> str:
        # Convert standalone '=' to words, but keep programming/comparison operators.
        return re.sub(r"(?<![<>=!])=(?![=])", " rovná se ", text)

    def _normalize_standalone_signed_numbers(self, text: str) -> str:
        def repl(match: re.Match) -> str:
            number_str = match.group(2)
            if isinstance(number_str, bytes):
                number_str = number_str.decode("utf-8", errors="ignore")

            # Keep temperature negatives for dedicated degree normalization path.
            tail = text[match.end():]
            if re.match(r"^\s*°", tail):
                return match.group(0)

            number_value = self._parse_number(number_str)
            if number_value is None:
                return match.group(0)

            return self._number_to_words_for_tts(-number_value)

        return self.SIGNED_NUMBER_IN_TEXT_RE.sub(repl, text)

    # -------------------------
    # Degree normalization
    # -------------------------

    def _normalize_degrees(self, tokens: List[str]) -> List[str]:
        out = []
        i = 0

        while i < len(tokens):
            tok = tokens[i]

            # Keep unary minus for degree expressions in the number token,
            # so "-5 °C" becomes "mínus pět stupňů Celsia".
            if tok in self.RANGE_DASHES and self._is_unary_minus_for_degree(tokens, i):
                i += 1
                continue

            # Pattern: 5 ° C
            if (
                i >= 1
                and tok == "°"
                and self.NUMBER_TOKEN_RE.match(tokens[i - 1])
            ):
                # already handled when number was processed
                i += 1
                continue

            # Pattern: 5° or 5 ° or 5 °C or 5°C
            if self.NUMBER_TOKEN_RE.match(tok):
                signed_tok = tok
                if self._has_unary_minus_prefix(tokens, i):
                    signed_tok = f"-{tok}"

                # Pattern: 35-40 °C / 18–22 °C / 18—22°F
                # Range is spoken with "až" and one shared degree unit.
                if i + 3 < len(tokens):
                    dash_tok = tokens[i + 1]
                    right_num_tok = tokens[i + 2]
                    if dash_tok in self.RANGE_DASHES and self.NUMBER_TOKEN_RE.match(right_num_tok):
                        after_right = tokens[i + 3]
                        unit_tok: Optional[str] = None

                        # 35-40 ° [C|F]
                        if after_right == "°":
                            next_unit = tokens[i + 4] if i + 4 < len(tokens) else None
                            unit_tok = next_unit if next_unit in {"C", "F"} else None
                            expanded = self._expand_degree_range_expression(tok, right_num_tok, unit_tok)
                            out.extend(expanded)
                            i += 5 if unit_tok is not None else 4
                            continue

                        # 35-40 °C / °F
                        if after_right in {"°C", "°F"}:
                            unit_tok = after_right[-1]
                            expanded = self._expand_degree_range_expression(tok, right_num_tok, unit_tok)
                            out.extend(expanded)
                            i += 4
                            continue

                next_tok = tokens[i + 1] if i + 1 < len(tokens) else None
                next2_tok = tokens[i + 2] if i + 2 < len(tokens) else None

                # 5°
                if next_tok == "°":
                    expanded = self._expand_degree_expression(signed_tok, next2_tok)
                    out.extend(expanded)
                    if next2_tok in {"C", "F"}:
                        i += 3
                    else:
                        i += 2
                    continue

                # tokenization may produce °C as one token in some inputs
                if next_tok in {"°C", "°F"}:
                    unit = next_tok[-1]
                    expanded = self._expand_degree_expression(signed_tok, unit)
                    out.extend(expanded)
                    i += 2
                    continue

            out.append(tok)
            i += 1

        return out

    def _has_unary_minus_prefix(self, tokens: List[str], idx: int) -> bool:
        if idx == 0:
            return False

        prev = tokens[idx - 1]
        if prev not in self.RANGE_DASHES:
            return False

        # If previous token is a number, dash belongs to a numeric range (35-40), not unary minus.
        return not (idx >= 2 and self.NUMBER_TOKEN_RE.match(tokens[idx - 2]))

    def _is_unary_minus_for_degree(self, tokens: List[str], idx: int) -> bool:
        if idx + 1 >= len(tokens):
            return False
        if not self.NUMBER_TOKEN_RE.match(tokens[idx + 1]):
            return False

        # Number-number pattern is a range, not unary minus.
        if idx >= 1 and self.NUMBER_TOKEN_RE.match(tokens[idx - 1]):
            return False

        after_number = tokens[idx + 2] if idx + 2 < len(tokens) else None
        if after_number in {"°C", "°F"}:
            return True
        if after_number == "°":
            unit = tokens[idx + 3] if idx + 3 < len(tokens) else None
            # Accept bare degree sign too ("-5 °") for robustness.
            return unit in {None, "C", "F"}
        return False

    def _expand_degree_range_expression(
        self,
        left_number_str: str,
        right_number_str: str,
        temp_unit: Optional[str],
    ) -> List[str]:
        left_value = self._parse_number(left_number_str)
        right_value = self._parse_number(right_number_str)

        if left_value is None or right_value is None:
            return [left_number_str, "až", right_number_str, "°"]

        left_cardinal = self._number_to_words_for_tts(left_value)
        right_cardinal = self._number_to_words_for_tts(right_value)

        # For numeric ranges, genitive plural is a stable neutral form for TTS output.
        result = [left_cardinal, "až", right_cardinal, "stupňů"]

        if temp_unit == "C":
            result.append("Celsia")
        elif temp_unit == "F":
            result.append("Fahrenheita")

        return result

    def _expand_degree_expression(
        self,
        number_str: str,
        temp_unit: Optional[str],
    ) -> List[str]:
        number_value = self._parse_number(number_str)

        # For TTS, decimals are acceptable as cardinal text + "stupně"
        if number_value is None:
            return [number_str, "°"]

        cardinal = self._number_to_words_for_tts(number_value)
        degree_word = self._degree_noun_form(number_value)

        result = [cardinal, degree_word]

        if temp_unit == "C":
            result.append("Celsia")
        elif temp_unit == "F":
            result.append("Fahrenheita")

        return result

    def _degree_noun_form(self, number_value: float) -> str:
        """
        Czech counting rule approximation:
        - 1 -> stupeň
        - 2,3,4 -> stupně
        - others -> stupňů
        Decimals default to 'stupně' or 'stupňů'; for TTS 'stupně' often sounds acceptable,
        but 'stupňů' is a safer generic fallback for non-integers.
        """
        if not float(number_value).is_integer():
            return "stupně"

        n = abs(int(number_value))
        if n % 100 != 11 and n % 10 == 1:
            return "stupeň"
        if n % 100 not in {12, 13, 14} and n % 10 in {2, 3, 4}:
            return "stupně"
        return "stupňů"

    # -------------------------
    # Ordinal normalization
    # -------------------------

    def _normalize_ordinals(self, tokens: List[str], tags: List[str]) -> List[str]:
        out = []

        for i, tok in enumerate(tokens):
            if self.ORDINAL_TOKEN_RE.match(tok):
                n = int(tok[:-1])
                gender, number, case = self._infer_features(i, tokens, tags)
                spoken = self._generate_ordinal_number(n, gender, number, case)
                out.append(spoken if spoken is not None else tok)
            else:
                out.append(tok)

        return out

    def _tag_tokens(self, tokens: List[str]) -> List[str]:
        forms = Forms()
        for tok in tokens:
            forms.push_back(tok)

        lemmas = TaggedLemmas()
        self.tagger.tag(forms, lemmas)
        return [lemmas[i].tag for i in range(len(lemmas))]

    def _infer_features(
        self,
        idx: int,
        tokens: List[str],
        tags: List[str]
    ) -> Tuple[str, str, str]:
        if idx + 1 < len(tokens) and tokens[idx + 1].lower() in self.MONTHS_GENITIVE:
            return ("M", "S", "2")

        for j in range(idx + 1, min(idx + 5, len(tokens))):
            tag = tags[j]
            if len(tag) >= 5 and tag[0] == "N":
                g, n, c = tag[2], tag[3], tag[4]
                if self._valid_gnc(g, n, c):
                    return (g, n, c)

        for j in range(idx + 1, min(idx + 5, len(tokens))):
            tag = tags[j]
            if len(tag) >= 5 and tag[0] in {"A", "P", "C"}:
                g, n, c = tag[2], tag[3], tag[4]
                if self._valid_gnc(g, n, c):
                    return (g, n, c)

        return ("M", "S", "1")

    @staticmethod
    def _valid_gnc(g: str, n: str, c: str) -> bool:
        return (
            g in {"M", "I", "F", "N", "H", "T", "Y", "Z", "X"}
            and n in {"S", "P", "D", "W", "X"}
            and c in {"1", "2", "3", "4", "5", "6", "7", "X"}
        )

    def _generate_ordinal_number(
        self,
        number: int,
        gender: str,
        number_cat: str,
        case: str
    ) -> Optional[str]:
        if number == 1000:
            return self._generate_ordinal_lemma("tisící", gender, number_cat, case)

        if not (0 <= number <= 999):
            return None

        lemmas = self._ordinal_lemmas(number)
        if not lemmas:
            return None

        generated = []
        for lemma in lemmas:
            form = self._generate_ordinal_lemma(lemma, gender, number_cat, case)
            if not form:
                return None
            generated.append(form)

        return " ".join(generated)

    def _ordinal_lemmas(self, number: int) -> List[str]:
        if 0 <= number <= 19:
            return [self.ORD_LEMMAS_1_19[number]]

        if number < 100:
            if number in self.ORD_TENS:
                return [self.ORD_TENS[number]]
            tens = (number // 10) * 10
            units = number % 10
            return [self.ORD_TENS[tens], self.ORD_LEMMAS_1_19[units]]

        if number < 1000:
            if number in self.ORD_HUNDREDS:
                return [self.ORD_HUNDREDS[number]]
            hundreds = (number // 100) * 100
            rest = number % 100
            return [self.ORD_HUNDREDS[hundreds], *self._ordinal_lemmas(rest)]

        return []

    def _generate_ordinal_lemma(
            self,
            lemma: str,
            gender: str,
            number_cat: str,
            case: str
    ) -> Optional[str]:
        forms_out = TaggedLemmasForms()
        wildcard = f"Cr{gender}{number_cat}{case}" + "?" * 10

        result = self.morpho.generate(lemma, wildcard, self.morpho.GUESSER, forms_out)
        if result < 0 or len(forms_out) == 0:
            return None

        prefix = f"Cr{gender}{number_cat}{case}"
        candidates = []

        for lemma_forms in forms_out:
            for form in lemma_forms.forms:
                candidates.append((form.form, form.tag))

        # First keep only candidates matching the requested prefix.
        matching = [(form, tag) for form, tag in candidates if tag.startswith(prefix)]
        if not matching:
            matching = candidates

        # Prefer forms with Czech diacritics.
        def score(item):
            form, tag = item
            diacritics = sum(1 for ch in form if ch in "áčďéěíňóřšťúůýžÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ")
            exact = 1 if tag.startswith(prefix) else 0
            return (exact, diacritics, len(form))

        best_form, _ = max(matching, key=score)
        return best_form

    # -------------------------
    # Cardinal number helpers
    # -------------------------

    def _parse_number(self, s: str) -> Optional[float]:
        try:
            return float(s.replace(",", "."))
        except ValueError:
            return None

    def _number_to_words_for_tts(self, n: float) -> str:
        if float(n).is_integer():
            return self._int_to_words(int(n))
        return self._decimal_to_words(n)

    def _int_to_words(self, n: int) -> str:
        if n < 0:
            return "mínus " + self._int_to_words(-n)

        if n == 0:
            return "nula"

        if n < 10:
            return self.CARD_UNITS[n]

        if n < 20:
            return self.CARD_TEENS[n]

        if n < 100:
            if n in self.CARD_TENS:
                return self.CARD_TENS[n]
            tens = (n // 10) * 10
            units = n % 10
            return f"{self.CARD_TENS[tens]} {self.CARD_UNITS[units]}"

        if n < 1000:
            if n in self.CARD_HUNDREDS:
                return self.CARD_HUNDREDS[n]
            hundreds = (n // 100) * 100
            rest = n % 100
            return f"{self.CARD_HUNDREDS[hundreds]} {self._int_to_words(rest)}"

        if n < 1_000_000:
            thousands = n // 1000
            rest = n % 1000

            if thousands == 1:
                left = "tisíc"
            elif 2 <= thousands <= 4:
                left = f"{self._int_to_words(thousands)} tisíce"
            else:
                left = f"{self._int_to_words(thousands)} tisíc"

            return left if rest == 0 else f"{left} {self._int_to_words(rest)}"

        return str(n)

    def _decimal_to_words(self, n: float) -> str:
        s = str(n).replace(".", ",")
        left, right = s.split(",", 1)
        right_digits = " ".join(self.CARD_UNITS[int(ch)] for ch in right if ch.isdigit())
        return f"{self._int_to_words(int(left))} celá {right_digits}"

    # -------------------------
    # Detokenization
    # -------------------------

    @staticmethod
    def _detokenize(tokens: List[str]) -> str:
        no_space_before = {".", ",", ";", ":", "!", "?", ")", "]", "}", "%"}
        no_space_after = {"(", "[", "{", "„", "«", ":"}

        out = []
        for i, tok in enumerate(tokens):
            if i == 0:
                out.append(tok)
                continue

            prev = tokens[i - 1]
            if tok in no_space_before or prev in no_space_after:
                out.append(tok)
            else:
                out.append(" " + tok)

        return "".join(out)