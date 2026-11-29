"""Constants shared by every script: languages, prompts, fonts, models, layers."""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
FONT_DIR = REPO_ROOT / "fonts"
ID_DIR = REPO_ROOT / "data" / "ids"

SEED = 42

# ----------------------------------------------------------------------------
# Languages
# ----------------------------------------------------------------------------
LANGS = ["en", "zh", "vi", "th", "hi"]          # behavioral comparison
TARGET_LANGS = ["th", "hi"]                      # intervention targets (donor = en)

XQUAD_URL = "https://github.com/google-deepmind/xquad/raw/master/xquad.{lang}.json"

# Fixed item sets (XQuAD ids are shared across languages).
#   test    = the first 400 XQuAD items  -> every reported number
#   heldout = items 401-700              -> held-out steering directions only
TEST_IDS = ID_DIR / "xquad_test_400.json"
HELDOUT_IDS = ID_DIR / "xquad_heldout_300.json"

# ----------------------------------------------------------------------------
# Prompts. Every question ends with the concise-answer suffix in its language.
# ----------------------------------------------------------------------------
CONCISE_SUFFIX = {
    "th": " ตอบคำถามโดยตรงและกระชับ โดยไม่มีคำอธิบายเพิ่มเติม",
    "en": " Answer directly and concisely without additional explanation.",
    "zh": " 直接简洁地回答,不要添加额外解释。",
    "vi": " Trả lời trực tiếp và ngắn gọn, không thêm giải thích nào khác.",
    "hi": " सीधे और संक्षेप में उत्तर दें, बिना अतिरिक्त व्याख्या के।",
}

# Oracle condition: the gold passage text is prepended to the question.
CONTEXT_LABELS = {
    "th": ("บริบท", "คำถาม"),
    "en": ("Context", "Question"),
    "zh": ("上下文", "问题"),
    "vi": ("Bối cảnh", "Câu hỏi"),
    "hi": ("संदर्भ", "प्रश्न"),
}

# ----------------------------------------------------------------------------
# Rendering (paper Sec. 3): black on white, 900 px wide, 40 px padding,
# 24 px font, 30 px line height; Thai and Chinese wrap by character.
# ----------------------------------------------------------------------------
RENDER = dict(width=900, padding=40, font_size=24, line_gap=6)
CHAR_WRAP_LANGS = ("zh", "th")
FONTS = {
    "en": "DejaVuSans.ttf",
    "zh": "NotoSansSC-VariableFont_wght.ttf",
    "vi": "BeVietnamPro-Regular.ttf",
    "th": "Garuda.ttf",
    "hi": "NotoSansDevanagari-VariableFont_wdth,wght.ttf",
}

# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
MODEL_ALIASES = {
    "qwen": "Qwen/Qwen3-VL-8B-Instruct",
    "gemma": "google/gemma-3-12b-it",
    "internvl": "OpenGVLab/InternVL3_5-8B-HF",
}
MODEL_NAMES = {"qwen": "Qwen3-VL-8B", "gemma": "Gemma-3-12B", "internvl": "InternVL3.5-8B"}

# Transformer block indices used in the paper.
#   top = final block (patching),  mid = ~75% depth (steering)
LAYERS = {
    "qwen": {"top": 35, "mid": 27, "n": 36},
    "gemma": {"top": 47, "mid": 36, "n": 48},
    "internvl": {"top": 35, "mid": 27, "n": 36},
}

MAX_NEW_TOKENS_BEHAVIOR = 64
MAX_NEW_TOKENS_INTERVENTION = 24
