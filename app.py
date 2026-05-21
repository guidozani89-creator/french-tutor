"""
LE MOTEUR // FRENCH B1+ NEUROADAPTIVE TUTOR
============================================================================
Single-file Streamlit application.

Architecture
------------
  • Streamlit front-end with pure-black HUD theme (smart-glasses simulation).
  • Anthropic Messages API with ephemeral prompt caching on stable system
    blocks (constitution + JSON schema reminder).
  • Pydantic schema gate on EVERY model output. Parse / validation failure
    triggers an automatic second pass with temperature=0.0 and an explicit
    corrective hint (LLM-drift defense).
  • Hardened st.session_state for cortisol (error_streak), success_streak,
    WMC (working memory capacity), MLU (mean length of utterance) and rolling
    latency telemetry — survives Streamlit's whole-script reruns.
  • Graceful degradation: if no API key or no SDK is available, falls back to
    a Pydantic-valid mock payload so the runtime simulators still exercise
    the full scaffolding loop.

Pedagogy
--------
  • VanPatten Input Processing Principles — force learners off the SVO /
    lexical-default strategies by topicalising morpheme-bearing constituents.
  • Robinson/Skehan task tripartition — pre-task lexical priming → referential
    task cycle → post-task language focus (revealed only at Phase 3).
  • Geeslin sociolinguistic variation — alternates registre formel ↔ informel.
  • Mayer multimedia: Signaling (highlighted morphemes), Modality (audio
    first), Redundancy avoidance (no visual text until after the answer).

Mission (dogfooded scenario)
----------------------------
Customs procedures, DOP-compliant labelling and export documentation for a
Salcis Pecorino Toscano DOP shipment from Monteriggioni to a French
distributor.

Run
---
    pip install streamlit anthropic pydantic gTTS
    streamlit run app.py
"""

import base64
import json
import os
import re
import time
import wave
from io import BytesIO
from typing import Literal, Optional

import streamlit as st
from pydantic import BaseModel, Field, ValidationError, field_validator

try:
    from anthropic import Anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False

try:
    from gtts import gTTS
    TTS_AVAILABLE = True
except ImportError:
    TTS_AVAILABLE = False


# =============================================================================
# DOMAIN CONSTANTS — mission scenario, target morphology, technical lexicon
# =============================================================================

MISSION_DEFAULT = (
    "Gestione delle procedure doganali, etichettatura di conformità "
    "agroalimentare e controllo dei documenti di export per una spedizione "
    "di Pecorino Toscano DOP dall'azienda Salcis (Monteriggioni) a un "
    "distributore in Francia."
)

# target_focus → CSV of surface morphemes to highlight at Reveal
TARGET_FOCUS_OPTIONS: dict[str, str] = {
    "Pronoms COD/COI antéposés":              "le, la, les, l', lui, leur, en, y",
    "Subjonctif après expression d'obligation": "que, faille, soit, ait, puisse, fasse",
    "Négation pleine formelle (ne...pas)":    "ne, n', pas, plus, jamais, aucun",
    "Conditionnel présent (formulation polie)": "voudrais, pourrait, faudrait, devrait, souhaiterait",
    "Passif administratif":                   "est exigé, doit être, sera transmis, a été délivré",
    "Inversion sujet-verbe (registre formel)": "pourriez-vous, sauriez-vous, êtes-vous, avez-vous",
}

LEXIQUE_TECHNIQUE: dict[str, list[tuple[str, str]]] = {
    "Douanes & Export": [
        ("le certificat sanitaire",        "il certificato sanitario"),
        ("la déclaration en douane (DAU)", "la dichiarazione doganale"),
        ("le numéro EORI",                 "il numero EORI"),
        ("l'agrément CE",                  "il bollo CE / numero di riconoscimento"),
        ("le bordereau de livraison",      "il documento di trasporto (DDT)"),
        ("les droits de douane",           "i dazi doganali"),
        ("le code SH",                     "il codice doganale (sistema armonizzato)"),
        ("le transitaire",                 "lo spedizioniere"),
    ],
    "DOP & Étiquetage": [
        ("l'Appellation d'Origine Protégée (AOP)", "la Denominazione d'Origine Protetta (DOP)"),
        ("la liste des ingrédients",       "l'elenco degli ingredienti"),
        ("les allergènes",                 "gli allergeni"),
        ("la date de durabilité minimale (DDM)", "il termine minimo di conservazione (TMC)"),
        ("le lot de fabrication",          "il lotto di produzione"),
        ("la dénomination de vente",       "la denominazione di vendita"),
        ("le poids net égoutté",           "il peso netto sgocciolato"),
        ("la traçabilité",                 "la tracciabilità"),
    ],
}


# =============================================================================
# PROMPT CONSTITUTION — stable, cacheable system blocks
# =============================================================================

SYSTEM_PROMPT_BASE = """<role>
You are the deterministic content engine of a French B1+ neuroadaptive tutor.
Your output is consumed directly by a Pydantic validator: ANY deviation from
the JSON contract causes a pipeline failure and a costly retry. You optimise
for schema fidelity above all else.
</role>

<output_contract priority="MAXIMUM">
Output EXACTLY one JSON object. No prose. No markdown fences. No commentary.
No leading whitespace, no leading newline. The FIRST character of your
response MUST be `{` and the LAST character MUST be `}`.
</output_contract>

<lexical_constraints priority="HIGH" rationale="VanPatten Input Processing Principles">
  <forbidden>
    <item>Temporal adverbs as primary tense signal in audio_stream_text:
          NEVER use "hier", "demain", "aujourd'hui", "maintenant",
          "ce matin", "la semaine dernière" as the lexical disambiguator
          of the target tense. (Learners use these adverbs as a shortcut
          to skip morphology — VanPatten's Lexical Preference Principle.)</item>
    <item>Simple SVO declaratives as the primary task vehicle.</item>
    <item>Redundant lexical reinforcement of the grammatical target
          (e.g. saying "déjà" when the target is passé composé,
          or "souvent" when the target is the imparfait of habit).</item>
  </forbidden>
  <required>
    <item>Force OVS, topicalised, cleft ("c'est ... qui/que ...") or
          dislocated structures whenever the target morpheme is anaphoric
          (pronouns, agreement, gender).</item>
    <item>Place the target morpheme in a position that requires grammatical
          processing to recover the referent or scope.</item>
    <item>Anchor every task in the agroalimentary export mission supplied
          by the user — vocabulary, agents, document types and procedural
          steps must come from that scenario.</item>
  </required>
  <negative_examples>
    <bad reason="temporal adverb betrays the tense — VanPatten violation">
      "Hier, j'ai expédié le fromage à Lyon."
    </bad>
    <bad reason="SVO + lexical redundancy with 'déjà'">
      "Le distributeur a déjà reçu le pecorino aujourd'hui."
    </bad>
    <bad reason="referent of 'le' is trivially recoverable from world knowledge">
      "Le certificat, je l'ai signé."
    </bad>
  </negative_examples>
  <positive_examples>
    <good reason="topicalised constituent + cleft forces processing of 'l'' and 'qui'">
      "Ce certificat sanitaire, c'est le douanier français qui l'a exigé au contrôle."
    </good>
    <good reason="dislocation + COI 'leur' forces referent recovery">
      "Aux autorités françaises, ces documents-là, il faut absolument les leur transmettre avant l'arrivée du camion."
    </good>
    <good reason="passive + agent-by-phrase forces processing of agreement">
      "Les étiquettes bilingues ont été validées par le service qualité de Salcis."
    </good>
  </positive_examples>
</lexical_constraints>

<sociolinguistic_register rationale="Geeslin variation">
  <formel>Use full negation "ne...pas / n'...pas", "vous", subject-verb
          inversion in questions ("Pourriez-vous me transmettre..."),
          "nous" (not "on"), nominalisation, passive voice.</formel>
  <informel>"ne"-drop is mandatory ("j'ai pas signé", "on a pas le temps"),
            "on" replaces "nous", est-ce que / intonational questions, oral
            shortenings, but lexicon stays professional.</informel>
</sociolinguistic_register>

<quiz_design>
  • Exactly 3 quiz_options.
  • Exactly one option has correct: true.
  • Distractors must be FORM-based, not meaning-based: wrong pronoun,
    wrong auxiliary, wrong agreement, wrong mood. NEVER make distractors
    factually absurd — the learner must not succeed by world knowledge.
  • audio_stream_text and visual_text_display contain the SAME sentence
    (the visual layer may add typographic emphasis the TTS will ignore).
  • task_prompt is a SHORT referential question in French driving attention
    to the target morpheme ("Qui a exigé le certificat ?", "Que faut-il
    transmettre aux autorités ?", "À qui les documents sont-ils destinés ?").
</quiz_design>

<feedback_design>
  recast_implicito_payload: reformulate the correct form WITHOUT metalanguage,
    as a natural confirmation echo in French.
  metalinguistic_esplicito_payload: 1–2 short French sentences naming the
    grammatical phenomenon, may contain inline <strong> and <code> HTML.
</feedback_design>
"""

JSON_SCHEMA_REMINDER = """<schema>
{
  "engine_control": {
    "version": "1.3",
    "delivery_mode": "audio_first",
    "target_focus": "<string, identical to the target_focus passed in the request>"
  },
  "task_metadata": {
    "task_id": "<short kebab-case slug, unique per task>",
    "mission_context": "<echo or refine the mission supplied by the user>",
    "max_working_memory_words": <int, MUST be within 8..15 and MUST respect the user's wmc_limit>
  },
  "content": {
    "audio_stream_text":   "<single French sentence, no temporal adverb shortcuts>",
    "visual_text_display": "<SAME sentence as audio_stream_text>",
    "task_prompt":         "<short French referential question driving attention to the morpheme>"
  },
  "interaction": {
    "question_type": "referential_task",
    "quiz_options": [
      {"option_id": "A", "label": "<string>", "correct": <bool>,
       "spatial_metadata": {"suggested_hud_position": "<top|center|bottom-left|bottom-right>", "depth_layer": <float 0..1>}},
      {"option_id": "B", "label": "<string>", "correct": <bool>,
       "spatial_metadata": {"suggested_hud_position": "<...>", "depth_layer": <float 0..1>}},
      {"option_id": "C", "label": "<string>", "correct": <bool>,
       "spatial_metadata": {"suggested_hud_position": "<...>", "depth_layer": <float 0..1>}}
    ]
  },
  "adaptive_feedback_loops": {
    "recast_implicito_payload":          "<French recast, no metalanguage>",
    "metalinguistic_esplicito_payload":  "<French metalinguistic explanation, may contain <strong>/<em>/<code>>"
  },
  "dichiarativo_sidebar": {
    "rule_title":     "<short French title>",
    "rule_body_html": "<HTML fragment: <p>, <ul>, <li>, <strong>, <em>, <code> ONLY — never <script> or event handlers>"
  }
}
</schema>
"""

PROMPT_OVERRIDE_DOPAMINE_RESCUE = """<override priority="MAXIMUM" reason="cortisol_spike_detected">
The learner has accumulated ≥3 consecutive errors OR exhibits a latency spike
above 200% of their rolling mean. The neuropedagogical objective is now
INVERTED: do NOT teach a new form. Instead, deliver a guaranteed-success
dopaminergic reward to reset cortisol.

Constraints for this single task:
  • max_working_memory_words MUST equal 8.
  • Use ONLY lexicon already primed in the immediate prior context
    (Pecorino, Salcis, certificat, douane, etiquette, lot).
  • The correct option must be lexically and structurally salient;
    distractors must be obviously implausible to a B1 learner while
    remaining of the same grammatical type (do not insult the learner).
  • Use the formal register and a short SVO sentence — this rescue task
    is the ONE moment the SVO prohibition is suspended.
</override>
"""

FALLBACK_CORRECTION_HINT = """<correction reason="prior_output_failed_pydantic_validation">
Your prior output failed JSON parsing or schema validation. Re-emit the
payload. Output the JSON object only. No fences. No prose. The first
character MUST be `{` and the last MUST be `}`. Re-check every required
field of the schema before responding.
</correction>
"""


# =============================================================================
# PYDANTIC SCHEMA GATE — runtime contract validation
# =============================================================================

class EngineControl(BaseModel):
    version: str
    delivery_mode: Literal["audio_first", "visual_first", "multimodal"]
    target_focus: str


class TaskMetadata(BaseModel):
    task_id: str
    mission_context: str
    max_working_memory_words: int = Field(ge=4, le=20)


class Content(BaseModel):
    audio_stream_text: str
    visual_text_display: str
    task_prompt: str


class SpatialMetadata(BaseModel):
    suggested_hud_position: str
    depth_layer: float = Field(ge=0.0, le=1.0)


class QuizOption(BaseModel):
    option_id: str
    label: str
    correct: bool
    spatial_metadata: SpatialMetadata


class Interaction(BaseModel):
    question_type: Literal["referential_task"]
    quiz_options: list[QuizOption] = Field(min_length=2, max_length=5)

    @field_validator("quiz_options")
    @classmethod
    def exactly_one_correct(cls, v: list[QuizOption]) -> list[QuizOption]:
        n = sum(1 for o in v if o.correct)
        if n != 1:
            raise ValueError(f"exactly one quiz option must be correct, got {n}")
        return v


class AdaptiveFeedbackLoops(BaseModel):
    recast_implicito_payload: str
    metalinguistic_esplicito_payload: str


class DichiarativoSidebar(BaseModel):
    rule_title: str
    rule_body_html: str

    @field_validator("rule_body_html")
    @classmethod
    def sanitize_html(cls, v: str) -> str:
        v = re.sub(r"<script.*?</script>", "", v, flags=re.IGNORECASE | re.DOTALL)
        v = re.sub(r"\son\w+\s*=", " data-blocked=", v, flags=re.IGNORECASE)
        return v


class TaskPayload(BaseModel):
    engine_control: EngineControl
    task_metadata: TaskMetadata
    content: Content
    interaction: Interaction
    adaptive_feedback_loops: AdaptiveFeedbackLoops
    dichiarativo_sidebar: DichiarativoSidebar


# =============================================================================
# SESSION STATE — hardened against Streamlit reruns
# =============================================================================

def init_session_state() -> None:
    """Initialise every piece of state ONCE. All subsequent reruns find it."""
    defaults: dict = {
        # Neurochemical / psychometric profile
        "error_streak":     0,
        "success_streak":   0,
        "total_correct":    0,
        "total_attempts":   0,
        "wmc_limit":       12,   # working memory capacity in words (8..15)
        "mlu":             10,   # mean length of utterance target  (8..15)
        "latencies":       [],   # rolling latencies in seconds
        "dopamine_rescue": False,
        "register":        "formel",
        "target_focus":    next(iter(TARGET_FOCUS_OPTIONS)),
        "mission":         MISSION_DEFAULT,

        # Task lifecycle
        "current_payload":    None,
        "phase":              "idle",   # idle | blind | resolution | reveal
        "selected_option_id": None,
        "last_was_correct":   None,
        "phase_started_at":   None,
        "task_history":       [],

        # Config
        "api_key":    (st.secrets.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_API_KEY", "")),
        "model":      "claude-sonnet-4-6",
        "last_error": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


# =============================================================================
# AUDIO — TTS with graceful degradation
# =============================================================================

@st.cache_data(show_spinner=False)
def synthesize_audio(text: str) -> Optional[bytes]:
    """French TTS via gTTS, cached by input text. None on failure."""
    if not TTS_AVAILABLE or not text:
        return None
    try:
        tts = gTTS(text=text, lang="fr", slow=False)
        buf = BytesIO()
        tts.write_to_fp(buf)
        return buf.getvalue()
    except Exception:
        return None


def silent_wav_bytes(duration_s: float = 0.4) -> bytes:
    """Small silent WAV so st.audio() still renders when TTS is unavailable."""
    buf = BytesIO()
    framerate = 16000
    n_frames = int(framerate * duration_s)
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(framerate)
        w.writeframes(b"\x00\x00" * n_frames)
    return buf.getvalue()


# =============================================================================
# ENGINE — Anthropic call with Pydantic gate and one-shot fallback retry
# =============================================================================

def build_user_message(mission: str, target_focus: str, target_morphemes: str,
                       register: str, wmc_limit: int, mlu: int,
                       dopamine_rescue: bool, correction: bool) -> str:
    parts = [
        "<task_request>",
        f"  <mission>{mission}</mission>",
        f"  <target_focus>{target_focus}</target_focus>",
        f"  <target_morphemes>{target_morphemes}</target_morphemes>",
        f"  <registre>{register}</registre>",
        f"  <max_working_memory_words>{wmc_limit}</max_working_memory_words>",
        f"  <target_mlu_words>{mlu}</target_mlu_words>",
        "</task_request>",
    ]
    if dopamine_rescue:
        parts.append(PROMPT_OVERRIDE_DOPAMINE_RESCUE)
    if correction:
        parts.append(FALLBACK_CORRECTION_HINT)
    parts.append("Generate the JSON payload now.")
    return "\n".join(parts)


def strip_code_fences(raw: str) -> str:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw[3:]
        if raw.lower().startswith("json"):
            raw = raw[4:]
        raw = raw.strip()
        if raw.endswith("```"):
            raw = raw[:-3].strip()
    return raw


def call_engine(client: "Anthropic", model: str, *, mission: str,
                target_focus: str, target_morphemes: str, register: str,
                wmc_limit: int, mlu: int, dopamine_rescue: bool
                ) -> tuple[Optional[TaskPayload], Optional[str]]:
    """Two-pass call: temp=0.6 then temp=0.0 with corrective hint on failure."""
    system_blocks = [
        {"type": "text", "text": SYSTEM_PROMPT_BASE,
         "cache_control": {"type": "ephemeral"}},
        {"type": "text", "text": JSON_SCHEMA_REMINDER,
         "cache_control": {"type": "ephemeral"}},
    ]

    last_error: Optional[str] = None
    for attempt in (1, 2):
        try:
            user_msg = build_user_message(
                mission=mission, target_focus=target_focus,
                target_morphemes=target_morphemes, register=register,
                wmc_limit=wmc_limit, mlu=mlu,
                dopamine_rescue=dopamine_rescue, correction=(attempt == 2),
            )
            resp = client.messages.create(
                model=model,
                max_tokens=2000,
                temperature=0.6 if attempt == 1 else 0.0,
                system=system_blocks,
                messages=[{"role": "user", "content": user_msg}],
            )
            raw = "".join(b.text for b in resp.content if hasattr(b, "text"))
            raw = strip_code_fences(raw)
            parsed = json.loads(raw)
            return TaskPayload.model_validate(parsed), None
        except (json.JSONDecodeError, ValidationError) as e:
            last_error = f"attempt {attempt}: {type(e).__name__}: {str(e)[:240]}"
            continue
        except Exception as e:
            return None, f"API error: {type(e).__name__}: {str(e)[:240]}"
    return None, last_error


# =============================================================================
# SCAFFOLDING — adaptive neurochemical regulation
# =============================================================================

def update_scaffolding(was_correct: bool, latency_s: float) -> None:
    s = st.session_state
    s.total_attempts += 1
    s.latencies.append(latency_s)
    s.latencies = s.latencies[-20:]

    if was_correct:
        s.total_correct += 1
        s.success_streak += 1
        s.error_streak = 0
    else:
        s.error_streak += 1
        s.success_streak = 0

    latency_spike = False
    if len(s.latencies) >= 4:
        recent = s.latencies[-5:-1]
        if recent:
            rolling = sum(recent) / len(recent)
            latency_spike = latency_s > 2.0 * rolling

    if s.error_streak >= 3 or latency_spike:
        s.dopamine_rescue = True
        s.wmc_limit = max(8, s.wmc_limit - 2)
        s.mlu = max(8, s.mlu - 1)
    else:
        s.dopamine_rescue = False

    if s.success_streak >= 5:
        s.mlu = min(15, s.mlu + 1)
        s.wmc_limit = min(15, s.wmc_limit + 1)
        s.success_streak = 0
        s.register = "informel" if s.register == "formel" else "formel"


# =============================================================================
# MOCK PAYLOAD — offline / no-key fallback that still satisfies the schema
# =============================================================================

def mock_payload() -> TaskPayload:
    return TaskPayload(
        engine_control=EngineControl(
            version="1.3", delivery_mode="audio_first",
            target_focus="Pronoms COD/COI antéposés",
        ),
        task_metadata=TaskMetadata(
            task_id=f"mock-{int(time.time()) % 10000}",
            mission_context=MISSION_DEFAULT,
            max_working_memory_words=12,
        ),
        content=Content(
            audio_stream_text=(
                "Ce certificat sanitaire, c'est le douanier français "
                "qui l'a exigé au contrôle de Vintimille."
            ),
            visual_text_display=(
                "Ce certificat sanitaire, c'est le douanier français "
                "qui l'a exigé au contrôle de Vintimille."
            ),
            task_prompt="Qui a exigé le certificat ?",
        ),
        interaction=Interaction(
            question_type="referential_task",
            quiz_options=[
                QuizOption(option_id="A", label="Le douanier français",
                           correct=True,
                           spatial_metadata=SpatialMetadata(
                               suggested_hud_position="top", depth_layer=0.8)),
                QuizOption(option_id="B", label="Le distributeur lyonnais",
                           correct=False,
                           spatial_metadata=SpatialMetadata(
                               suggested_hud_position="center", depth_layer=0.5)),
                QuizOption(option_id="C", label="L'exportateur Salcis",
                           correct=False,
                           spatial_metadata=SpatialMetadata(
                               suggested_hud_position="bottom-right", depth_layer=0.3)),
            ],
        ),
        adaptive_feedback_loops=AdaptiveFeedbackLoops(
            recast_implicito_payload=(
                "Oui, c'est bien le douanier français qui l'a exigé au contrôle."
            ),
            metalinguistic_esplicito_payload=(
                "Le pronom <strong>l'</strong> reprend 'ce certificat sanitaire'. "
                "La structure clivée <code>c'est ... qui ...</code> met l'agent en relief."
            ),
        ),
        dichiarativo_sidebar=DichiarativoSidebar(
            rule_title="Pronom COD antéposé en structure clivée",
            rule_body_html=(
                "<p>Dans la structure <strong>c'est ... qui / que</strong>, "
                "le pronom complément (<code>le, la, les, l'</code>) précède "
                "directement le verbe :</p>"
                "<ul>"
                "<li>C'est lui qui <strong>l'</strong>a signé.</li>"
                "<li>Ce sont eux qui <strong>les</strong> ont expédiés.</li>"
                "<li>C'est l'inspecteur qui <strong>nous l'</strong>a demandé.</li>"
                "</ul>"
                "<p><em>Cette structure est typique du registre formel "
                "et de la communication écrite professionnelle.</em></p>"
            ),
        ),
    )


# =============================================================================
# UI HELPERS — morpheme signaling + simulators
# =============================================================================

def highlight_morphemes(text: str, morphemes_csv: str) -> str:
    """Wrap target morphemes in a highlighted span (Mayer Signaling Principle)."""
    if not morphemes_csv:
        return text
    targets = sorted(
        [t.strip() for t in morphemes_csv.split(",") if t.strip()],
        key=len, reverse=True,
    )
    out = text
    for t in targets:
        if t.endswith("'"):
            # French elision: match "l'" not preceded by a letter
            pattern = re.compile(
                rf"(?<![A-Za-zÀ-ÿ]){re.escape(t)}",
                flags=re.IGNORECASE)
        else:
            pattern = re.compile(rf"\b{re.escape(t)}\b", flags=re.IGNORECASE)
        out = pattern.sub(
            lambda m: f'<span class="target-morpheme">{m.group(0)}</span>', out)
    return out


def load_mock_and_advance(correct: bool) -> None:
    """Simulator: inject a mock task and auto-resolve it as correct/error."""
    s = st.session_state
    s.current_payload = mock_payload()
    options = s.current_payload.interaction.quiz_options
    if correct:
        chosen = next(o for o in options if o.correct)
    else:
        chosen = next(o for o in options if not o.correct)
    s.selected_option_id = chosen.option_id
    s.last_was_correct = chosen.correct
    update_scaffolding(was_correct=chosen.correct, latency_s=2.5)
    s.task_history.append({
        "task_id":   s.current_payload.task_metadata.task_id,
        "correct":   chosen.correct,
        "latency_s": 2.5,
        "target":    s.current_payload.engine_control.target_focus,
        "simulated": True,
    })
    s.phase = "reveal"


def reset_session() -> None:
    for k in list(st.session_state.keys()):
        del st.session_state[k]
    init_session_state()


# =============================================================================
# ENGINE INVOCATION — orchestration entry-point
# =============================================================================

def generate_and_load_task() -> None:
    s = st.session_state

    if not s.api_key or not ANTHROPIC_AVAILABLE:
        s.current_payload = mock_payload()
        s.phase = "blind"
        s.selected_option_id = None
        s.last_was_correct = None
        s.last_error = (
            "API non configurée — payload mock chargé. "
            "Inserisci una API key Anthropic nella sidebar per il motore live."
        )
        return

    target_morphemes = TARGET_FOCUS_OPTIONS.get(s.target_focus, "")
    client = Anthropic(api_key=s.api_key)
    payload, err = call_engine(
        client=client, model=s.model,
        mission=s.mission, target_focus=s.target_focus,
        target_morphemes=target_morphemes, register=s.register,
        wmc_limit=s.wmc_limit, mlu=s.mlu,
        dopamine_rescue=s.dopamine_rescue,
    )
    if payload is None:
        s.last_error = err
        s.current_payload = mock_payload()
    else:
        s.last_error = None
        s.current_payload = payload

    s.phase = "blind"
    s.selected_option_id = None
    s.last_was_correct = None


# =============================================================================
# CSS — pure black HUD, JetBrains Mono / Inter, accent #00E5FF
# =============================================================================

HUD_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Inter:wght@300;400;600;700&display=swap');

:root {
  --hud-bg:     #000000;
  --hud-panel:  #0A0A0A;
  --hud-line:   #1A1A1A;
  --hud-text:   #FFFFFF;
  --hud-mute:   #666666;
  --hud-accent: #00E5FF;
  --hud-warn:   #FF3366;
  --hud-ok:     #00FF88;
}

.stApp, [data-testid="stAppViewContainer"] {
  background-color: var(--hud-bg) !important;
  color: var(--hud-text) !important;
}
[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stToolbar"] { background: transparent !important; }

[data-testid="stSidebar"], [data-testid="stSidebar"] > div {
  background-color: var(--hud-panel) !important;
  border-right: 1px solid var(--hud-line);
}
[data-testid="stSidebar"] * { color: #DDDDDD !important; }
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
  color: var(--hud-accent) !important;
  font-family: 'JetBrains Mono', monospace !important;
  letter-spacing: 0.05em;
}

h1, h2, h3 {
  color: var(--hud-text) !important;
  font-family: 'JetBrains Mono', monospace !important;
  letter-spacing: 0.04em;
  font-weight: 600;
}
p, li, label, .stMarkdown div { font-family: 'Inter', sans-serif; }

.stButton > button {
  background-color: transparent;
  color: var(--hud-text);
  border: 1px solid var(--hud-line);
  border-radius: 2px;
  font-family: 'JetBrains Mono', monospace;
  letter-spacing: 0.04em;
  padding: 0.65rem 1rem;
  transition: all 0.15s ease;
  width: 100%;
}
.stButton > button:hover {
  border-color: var(--hud-accent);
  color: var(--hud-accent);
  box-shadow: 0 0 14px rgba(0, 229, 255, 0.35);
}
.stButton > button[kind="primary"] {
  border-color: var(--hud-accent);
  color: var(--hud-accent);
  background-color: rgba(0, 229, 255, 0.05);
}

input, textarea, select,
.stTextInput input, .stTextArea textarea, .stSelectbox div[data-baseweb="select"] > div {
  background-color: #050505 !important;
  color: var(--hud-text) !important;
  border: 1px solid var(--hud-line) !important;
  font-family: 'JetBrains Mono', monospace !important;
}

.hud-panel {
  border: 1px solid var(--hud-line);
  padding: 1.5rem;
  background: linear-gradient(180deg, #050505 0%, #000000 100%);
  font-size: 1.3rem;
  line-height: 1.7;
  margin: 1rem 0;
  font-family: 'Inter', sans-serif;
}
.target-morpheme {
  color: var(--hud-accent);
  font-weight: 700;
  text-shadow: 0 0 8px rgba(0, 229, 255, 0.55);
  border-bottom: 1px solid var(--hud-accent);
  padding-bottom: 1px;
}

.metric-label {
  color: var(--hud-mute);
  font-size: 0.7rem;
  text-transform: uppercase;
  letter-spacing: 0.14em;
  font-family: 'JetBrains Mono', monospace;
}
.metric-value {
  color: var(--hud-accent);
  font-family: 'JetBrains Mono', monospace;
  font-size: 1.7rem;
  font-weight: 600;
  line-height: 1;
  margin: 0.25rem 0;
}
.metric-sub {
  color: var(--hud-mute);
  font-size: 0.7rem;
  font-family: 'JetBrains Mono', monospace;
}
.metric-card {
  border: 1px solid var(--hud-line);
  padding: 0.9rem 1rem;
  margin-bottom: 0.55rem;
  background: #040404;
}

.alert-rescue {
  background: rgba(255, 51, 102, 0.08);
  border: 1px solid var(--hud-warn);
  color: var(--hud-warn);
  padding: 0.65rem 1rem;
  font-family: 'JetBrains Mono', monospace;
  letter-spacing: 0.08em;
  text-align: center;
  margin: 0.6rem 0;
  animation: pulseWarn 1.6s infinite;
}
@keyframes pulseWarn {
  0%, 100% { box-shadow: 0 0 0  rgba(255, 51, 102, 0.0); }
  50%      { box-shadow: 0 0 16px rgba(255, 51, 102, 0.45); }
}

.phase-tag {
  display: inline-block;
  border: 1px solid var(--hud-accent);
  color: var(--hud-accent);
  padding: 0.1rem 0.55rem;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.7rem;
  letter-spacing: 0.15em;
  margin-bottom: 0.8rem;
}

.stAlert    { background: #050505 !important; border: 1px solid var(--hud-line) !important; }
.stSuccess  { border-left: 3px solid var(--hud-ok)   !important; }
.stError    { border-left: 3px solid var(--hud-warn) !important; }
.stInfo     { border-left: 3px solid var(--hud-accent) !important; }
hr, .stDivider { border-color: var(--hud-line) !important; }
.block-container { padding-top: 2rem !important; }
</style>
"""


# =============================================================================
# RENDER — sidebar (declarative panel)
# =============================================================================

def render_sidebar() -> None:
    s = st.session_state
    st.markdown("## ◢ DICHIARATIVO")
    st.markdown('<div class="metric-label">Mémoire déclarative // règles &amp; lexique</div>',
                unsafe_allow_html=True)
    st.markdown("---")

    with st.expander("⚙ Configuration", expanded=not bool(s.api_key)):
        s.api_key = st.text_input("Anthropic API key", value=s.api_key, type="password",
                                  help="Falls back to mock payloads if empty.")
        s.model = st.selectbox(
            "Model",
            ["claude-sonnet-4-6", "claude-opus-4-7", "claude-opus-4-6",
             "claude-haiku-4-5-20251001"],
            index=0,
        )
        s.mission = st.text_area("Mission", value=s.mission, height=140)
        s.target_focus = st.selectbox(
            "Target morphology",
            list(TARGET_FOCUS_OPTIONS.keys()),
            index=list(TARGET_FOCUS_OPTIONS.keys()).index(s.target_focus),
        )
        s.register = st.radio("Registre",
                              ["formel", "informel"],
                              index=0 if s.register == "formel" else 1,
                              horizontal=True)
        if st.button("↺ Réinitialiser la session"):
            reset_session()
            st.rerun()

    st.markdown("---")

    # PRE-TASK lexical priming (visible during idle/blind/resolution)
    if s.phase in ("idle", "blind", "resolution"):
        st.markdown("### PRE-TASK // LEXIQUE")
        for section, items in LEXIQUE_TECHNIQUE.items():
            with st.expander(section, expanded=False):
                for fr, it in items:
                    st.markdown(f"**{fr}**  \n_{it}_")

    # POST-TASK declarative rule — unlocks at Phase 3
    if s.phase == "reveal" and s.current_payload is not None:
        st.markdown("### POST-TASK // LANGUAGE FOCUS")
        rule = s.current_payload.dichiarativo_sidebar
        st.markdown(f"**{rule.rule_title}**")
        st.markdown(rule.rule_body_html, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 🧪 SIMULATEURS RUNTIME")
    sim_col1, sim_col2 = st.columns(2)
    if sim_col1.button("✓ Correct", key="sim_correct"):
        load_mock_and_advance(correct=True)
        st.rerun()
    if sim_col2.button("✗ Erreur", key="sim_error"):
        load_mock_and_advance(correct=False)
        st.rerun()
    st.caption("Hammer ✗ 3 fois pour déclencher le DOPAMINE RESCUE.")


# =============================================================================
# RENDER — HUD (procedural panel, left main column)
# =============================================================================

def render_hud() -> None:
    s = st.session_state
    st.markdown("# ◢ LE MOTEUR ◣")
    st.markdown('<div class="metric-label">Neuroadaptive French Tutor // B1+ // Audio-First HUD</div>',
                unsafe_allow_html=True)
    st.markdown("")

    # IDLE -----------------------------------------------------------------
    if s.phase == "idle":
        st.markdown('<span class="phase-tag">PHASE 0 // IDLE</span>',
                    unsafe_allow_html=True)
        st.markdown(f"**Mission active**\n\n{s.mission}")
        st.markdown(f"**Focus morphologique**  \n`{s.target_focus}`  \n"
                    f"_morphèmes cibles :_ `{TARGET_FOCUS_OPTIONS.get(s.target_focus, '')}`")
        if st.button("▶ LANCER LA SESSION", type="primary", key="launch"):
            generate_and_load_task()
            st.rerun()
        return

    if s.current_payload is None:
        st.warning("Etat incohérent. Réinitialise.")
        if st.button("↺ Reset"):
            reset_session(); st.rerun()
        return

    payload = s.current_payload
    target_morphemes = TARGET_FOCUS_OPTIONS.get(payload.engine_control.target_focus, "")

    # PHASE 1 — BLIND ------------------------------------------------------
    if s.phase == "blind":
        st.markdown('<span class="phase-tag">PHASE 1 // BLIND · AUDIO ONLY</span>',
                    unsafe_allow_html=True)
        st.markdown(f"**Tâche référentielle**  \n_{payload.content.task_prompt}_")
        audio = synthesize_audio(payload.content.audio_stream_text)
        if audio:
            st.audio(audio, format="audio/mp3")
        else:
            st.audio(silent_wav_bytes(), format="audio/wav")
            st.caption("⚠ TTS indisponible — installe `gTTS` pour la synthèse vocale française.")
        st.markdown("")
        if st.button("J'ai écouté ▸ passer aux options", type="primary",
                     key="blind_to_resolution"):
            s.phase = "resolution"
            s.phase_started_at = time.time()
            st.rerun()
        return

    # PHASE 2 — RESOLUTION -------------------------------------------------
    if s.phase == "resolution":
        st.markdown('<span class="phase-tag">PHASE 2 // RÉSOLUTION</span>',
                    unsafe_allow_html=True)
        st.markdown(f"### {payload.content.task_prompt}")
        st.caption("Les options sont triées par profondeur spatiale HUD (proximate en premier).")
        ordered = sorted(payload.interaction.quiz_options,
                         key=lambda o: -o.spatial_metadata.depth_layer)
        for opt in ordered:
            pos = opt.spatial_metadata.suggested_hud_position
            depth = opt.spatial_metadata.depth_layer
            if st.button(f"[{opt.option_id}]  {opt.label}    ·  {pos} · z={depth:.2f}",
                         key=f"opt_{opt.option_id}"):
                latency = time.time() - (s.phase_started_at or time.time())
                s.selected_option_id = opt.option_id
                s.last_was_correct = opt.correct
                update_scaffolding(was_correct=opt.correct, latency_s=latency)
                s.task_history.append({
                    "task_id":   payload.task_metadata.task_id,
                    "correct":   opt.correct,
                    "latency_s": round(latency, 2),
                    "target":    payload.engine_control.target_focus,
                    "simulated": False,
                })
                s.phase = "reveal"
                st.rerun()
        return

    # PHASE 3 — REVEAL -----------------------------------------------------
    if s.phase == "reveal":
        st.markdown('<span class="phase-tag">PHASE 3 // REVEAL · TEXTE DÉVERROUILLÉ</span>',
                    unsafe_allow_html=True)
        highlighted = highlight_morphemes(payload.content.visual_text_display, target_morphemes)
        st.markdown(f'<div class="hud-panel">{highlighted}</div>', unsafe_allow_html=True)

        selected = next(o for o in payload.interaction.quiz_options
                        if o.option_id == s.selected_option_id)
        if s.last_was_correct:
            st.success(f"✓  [{selected.option_id}] {selected.label}")
            st.markdown("**Recast implicite**  \n"
                        + payload.adaptive_feedback_loops.recast_implicito_payload)
        else:
            correct_opt = next(o for o in payload.interaction.quiz_options if o.correct)
            st.error(f"✗  [{selected.option_id}] {selected.label}  ·  "
                     f"bonne réponse → [{correct_opt.option_id}] {correct_opt.label}")
            st.markdown("**Feedback métalinguistique**  \n"
                        + payload.adaptive_feedback_loops.metalinguistic_esplicito_payload,
                        unsafe_allow_html=True)

        st.markdown("")
        if st.button("Prochaine tâche ▸", type="primary", key="next_task"):
            generate_and_load_task()
            st.rerun()


# =============================================================================
# RENDER — telemetry (right column, neurochemical profile)
# =============================================================================

def metric_card(label: str, value: str, sub: str = "") -> None:
    st.markdown(
        f'<div class="metric-card">'
        f'<div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div>'
        f'<div class="metric-sub">{sub}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_metrics() -> None:
    s = st.session_state
    st.markdown("## ◢ TÉLÉMÉTRIE")
    st.markdown('<div class="metric-label">Profil psychométrique runtime</div>',
                unsafe_allow_html=True)
    st.markdown("")

    if s.dopamine_rescue:
        st.markdown('<div class="alert-rescue">⚠ DOPAMINE RESCUE ACTIVE</div>',
                    unsafe_allow_html=True)

    acc = (s.total_correct / s.total_attempts * 100) if s.total_attempts else 0
    metric_card("ACCURACY", f"{acc:.0f}%", f"{s.total_correct} / {s.total_attempts}")
    metric_card("ERROR STREAK", str(s.error_streak), "→ rescue déclenché à 3")
    metric_card("SUCCESS STREAK", str(s.success_streak), "→ escalade à 5")
    metric_card("WMC (mots)", str(s.wmc_limit), "fenêtre 8–15")
    metric_card("MLU (cible)", str(s.mlu), "fenêtre 8–15")
    metric_card("REGISTRE", s.register.upper(), "Geeslin variation")

    if s.latencies:
        avg = sum(s.latencies) / len(s.latencies)
        last = s.latencies[-1]
        metric_card("LATENCE", f"Ø {avg:.1f}s", f"dernier · {last:.1f}s")

    if s.task_history:
        with st.expander(f"📜 Historique ({len(s.task_history)})"):
            for h in reversed(s.task_history[-12:]):
                glyph = "✓" if h["correct"] else "✗"
                tag = " [sim]" if h.get("simulated") else ""
                st.markdown(
                    f"`{glyph}` `{h['target'][:28]}` · `{h['latency_s']}s`{tag}"
                )

    if s.last_error:
        with st.expander("⚠ Dernière erreur engine"):
            st.code(s.last_error, language="text")


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    st.set_page_config(
        page_title="LE MOTEUR // French B1+ HUD",
        page_icon="◢",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(HUD_CSS, unsafe_allow_html=True)
    init_session_state()

    with st.sidebar:
        render_sidebar()

    col_hud, col_metrics = st.columns([2, 1], gap="large")
    with col_hud:
        render_hud()
    with col_metrics:
        render_metrics()


if __name__ == "__main__":
    main()
