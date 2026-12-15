"""MidCue streaming NLU for anticipatory shopping requests.

Extracts category, colour, size, brand, and max_price word by word while
tracking mid-request corrections, Hinglish phrases, and closing cues.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

CATEGORY_SYNONYMS: Dict[str, str] = {
    # running shoes
    "running shoes": "running shoes",
    "running shoe": "running shoes",
    "running sneakers": "running shoes",
    "running sneaker": "running shoes",
    "runners": "running shoes",
    "runner": "running shoes",
    "jogging shoes": "running shoes",
    "jogging shoe": "running shoes",
    "jogging sneakers": "running shoes",
    "sports shoes": "running shoes",
    "sport shoes": "running shoes",
    "athletic shoes": "running shoes",
    "marathon shoes": "running shoes",
    "track shoes": "running shoes",
    "trainers": "running shoes",
    "daudne wale joote": "running shoes",
    "running joote": "running shoes",
    "जूते": "running shoes",
    # sneakers
    "sneakers": "sneakers",
    "sneaker": "sneakers",
    "sneekers": "sneakers",
    "snkrs": "sneakers",
    "casual shoes": "sneakers",
    "casual shoe": "sneakers",
    "casual sneakers": "sneakers",
    "casual sneaker": "sneakers",
    "walking shoes": "sneakers",
    "canvas shoes": "sneakers",
    "skate shoes": "sneakers",
    "tennis shoes": "sneakers",
    "kicks": "sneakers",
    "lifestyle shoes": "sneakers",
    "street shoes": "sneakers",
    "casual joote": "sneakers",
    # sandals
    "sandals": "sandals",
    "sandal": "sandals",
    "sndl": "sandals",
    "slides": "sandals",
    "slide": "sandals",
    "sliders": "sandals",
    "slider": "sandals",
    "floaters": "sandals",
    "floater": "sandals",
    "slippers": "sandals",
    "slipper": "sandals",
    "flip flops": "sandals",
    "flip flop": "sandals",
    "flip-flops": "sandals",
    "flipflops": "sandals",
    "chappal": "sandals",
    "chappals": "sandals",
    "चप्पल": "sandals",
    # t-shirts
    "t-shirts": "t-shirts",
    "t-shirt": "t-shirts",
    "tshirts": "t-shirts",
    "tshirt": "t-shirts",
    "tshrt": "t-shirts",
    "t shirts": "t-shirts",
    "t shirt": "t-shirts",
    "tee shirt": "t-shirts",
    "tee shirts": "t-shirts",
    "tees": "t-shirts",
    "tee": "t-shirts",
    "polo shirt": "t-shirts",
    "polo t shirt": "t-shirts",
    "round neck": "t-shirts",
    "crew neck": "t-shirts",
    "polo": "t-shirts",
    "टीशर्ट": "t-shirts",
    # shirts
    "shirts": "shirts",
    "shirt": "shirts",
    "shrt": "shirts",
    "casual shirt": "shirts",
    "casual shirts": "shirts",
    "formal shirt": "shirts",
    "formal shirts": "shirts",
    "collared shirt": "shirts",
    "collared shirts": "shirts",
    "full sleeve shirt": "shirts",
    "full-sleeve shirt": "shirts",
    "button down shirt": "shirts",
    "button down": "shirts",
    "button-down": "shirts",
    "kameez": "shirts",
    "kamees": "shirts",
    "शर्ट": "shirts",
    # jeans
    "jeans": "jeans",
    "jean": "jeans",
    "jeen": "jeans",
    "jeens": "jeans",
    "jens": "jeans",
    "pair of jeans": "jeans",
    "denims": "jeans",
    "denim": "jeans",
    "जींस": "jeans",
    # dresses
    "dresses": "dresses",
    "dress": "dresses",
    "frock": "dresses",
    "gown": "dresses",
    "sundress": "dresses",
    "one piece": "dresses",
    "one-piece": "dresses",
    # kurtas
    "kurtas": "kurtas",
    "kurta": "kurtas",
    "kurtha": "kurtas",
    "kurti": "kurtas",
    "kurthi": "kurtas",
    "kurtis": "kurtas",
    "tunic": "kurtas",
    "कुर्ता": "kurtas",
    "कुर्ती": "kurtas",
    # hoodies
    "hoodies": "hoodies",
    "hoodie": "hoodies",
    "hoody": "hoodies",
    "huddi": "hoodies",
    "hudi": "hoodies",
    "pullover": "hoodies",
    "hooded sweatshirt": "hoodies",
    "hooded sweatshirts": "hoodies",
    "sweatshirt": "hoodies",
    "sweatshirts": "hoodies",
    "हुडी": "hoodies",
    # jackets
    "jackets": "jackets",
    "jacket": "jackets",
    "jckt": "jackets",
    "jaket": "jackets",
    "windcheater": "jackets",
    "windbreaker": "jackets",
    "overcoat": "jackets",
    "shacket": "jackets",
    "denim jacket": "jackets",
    "puffer": "jackets",
    "bomber": "jackets",
    "parka": "jackets",
    "coat": "jackets",
    "जैकेट": "jackets",
    # track pants
    "track pants": "track pants",
    "track pant": "track pants",
    "trackpants": "track pants",
    "trackpant": "track pants",
    "tracksuit": "track pants",
    "joggers": "track pants",
    "jogger": "track pants",
    "sweatpants": "track pants",
    "sweat pants": "track pants",
    "track trousers": "track pants",
    "trousers": "track pants",
    "pyjama": "track pants",
    "pajama": "track pants",
    "cargo": "track pants",
    "lower": "track pants",
    "lowers": "track pants",
    # backpacks
    "backpacks": "backpacks",
    "backpack": "backpacks",
    "bckpck": "backpacks",
    "bag pack": "backpacks",
    "bag packs": "backpacks",
    "bagpack": "backpacks",
    "bag-pack": "backpacks",
    "rucksack": "backpacks",
    "rucksacks": "backpacks",
    "daypack": "backpacks",
    "school bag": "backpacks",
    "laptop bag": "backpacks",
    "बैग": "backpacks",
    # caps
    "caps": "caps",
    "cap": "caps",
    "baseball cap": "caps",
    "snapback": "caps",
    "snapbacks": "caps",
    "hat": "caps",
    "hats": "caps",
    "topi": "caps",
    "टोपी": "caps",
    # headphones
    "headphones": "headphones",
    "headphone": "headphones",
    "headset": "headphones",
    "headsets": "headphones",
    "earphones": "headphones",
    "earbuds": "headphones",
    # watches
    "watches": "watches",
    "watch": "watches",
    "watc": "watches",
    "wrist watch": "watches",
    "wrist watches": "watches",
    "wristwatch": "watches",
    "wristwatches": "watches",
    "timepiece": "watches",
    "ghadi": "watches",
    "घड़ी": "watches",
    # wallets
    "wallets": "wallets",
    "wallet": "wallets",
    "walet": "wallets",
    "billfold": "wallets",
    "cardholder": "wallets",
    "card holder": "wallets",
    "purse": "wallets",
    "batua": "wallets",
    "बटुआ": "wallets",
    "पर्स": "wallets",
}

COLOUR_SYNONYMS: Dict[str, str] = {
    "beige": "beige",
    "cream": "beige",
    "khaki": "beige",
    "nude": "beige",
    "biscuit": "beige",
    "off white": "beige",
    "off-white": "beige",
    "sand": "beige",
    "ivory": "beige",
    "black": "black",
    "blak": "black",
    "kaala": "black",
    "kala": "black",
    "kaale": "black",
    "kali": "black",
    "काला": "black",
    "काले": "black",
    "काली": "black",
    "charcoal": "black",
    "blue": "blue",
    "blu": "blue",
    "bluw": "blue",
    "blew": "blue",
    "neela": "blue",
    "nila": "blue",
    "neele": "blue",
    "nili": "blue",
    "नीला": "blue",
    "नीले": "blue",
    "नीली": "blue",
    "aasmani": "blue",
    "sky blue": "blue",
    "royal blue": "blue",
    "light blue": "blue",
    "brown": "brown",
    "bhura": "brown",
    "bhoora": "brown",
    "bhure": "brown",
    "bhoori": "brown",
    "भूरा": "brown",
    "भूरी": "brown",
    "chocolate": "brown",
    "coffee": "brown",
    "gold": "gold",
    "golden": "gold",
    "sunehra": "gold",
    "sunehri": "gold",
    "green": "green",
    "grn": "green",
    "gren": "green",
    "hara": "green",
    "hari": "green",
    "hare": "green",
    "हरा": "green",
    "हरे": "green",
    "हरी": "green",
    "emerald": "green",
    "mint": "green",
    "grey": "grey",
    "gray": "grey",
    "gry": "grey",
    "griy": "grey",
    "slate": "grey",
    "ash": "grey",
    "maroon": "maroon",
    "mrn": "maroon",
    "burgundy": "maroon",
    "wine": "maroon",
    "mehroon": "maroon",
    "navy": "navy",
    "navvy": "navy",
    "navy blue": "navy",
    "dark blue": "navy",
    "dark navy": "navy",
    "midnight blue": "navy",
    "olive": "olive",
    "olive green": "olive",
    "khaki green": "olive",
    "army green": "olive",
    "military green": "olive",
    "pink": "pink",
    "pnk": "pink",
    "pinc": "pink",
    "gulabi": "pink",
    "gulaabi": "pink",
    "गुलाबी": "pink",
    "rose": "pink",
    "magenta": "pink",
    "red": "red",
    "redd": "red",
    "laal": "red",
    "lal": "red",
    "लाल": "red",
    "crimson": "red",
    "scarlet": "red",
    "silver": "silver",
    "chandi": "silver",
    "tan": "tan",
    "camel": "tan",
    "caramel": "tan",
    "white": "white",
    "wite": "white",
    "whte": "white",
    "safed": "white",
    "saphed": "white",
    "सफेद": "white",
    "सफ़ेद": "white",
    "yellow": "yellow",
    "peela": "yellow",
    "pila": "yellow",
    "peeli": "yellow",
    "पीला": "yellow",
    "पीली": "yellow",
    "mustard": "yellow",
    "haldi": "yellow",
}

SIZE_SYNONYMS: Dict[str, str] = {
    "xs": "XS",
    "x-small": "XS",
    "x small": "XS",
    "extra small": "XS",
    "extra-small": "XS",
    "s": "S",
    "small": "S",
    "small-sized": "S",
    "small sized": "S",
    "chhota": "S",
    "m": "M",
    "medium": "M",
    "medium-sized": "M",
    "medium sized": "M",
    "l": "L",
    "large": "L",
    "large-sized": "L",
    "large sized": "L",
    "bada": "L",
    "xl": "XL",
    "1xl": "XL",
    "1-xl": "XL",
    "x-large": "XL",
    "x large": "XL",
    "extra large": "XL",
    "extra-large": "XL",
    "xxl": "XXL",
    "2xl": "XXL",
    "xx-large": "XXL",
    "xx large": "XXL",
    "double xl": "XXL",
    "double-xl": "XXL",
    "double extra large": "XXL",
    "extra extra large": "XXL",
    "xxs": "XXS",
    "2xs": "XXS",
    "extra extra small": "XXS",
    "double xs": "XXS",
    "double extra small": "XXS",
    "3xl": "3XL",
    "xxxl": "3XL",
    "xxx-large": "3XL",
    "xxx large": "3XL",
    "triple xl": "3XL",
    "triple large": "3XL",
    "triple extra large": "3XL",
    "extra extra extra large": "3XL",
    "4xl": "4XL",
    "5xl": "5XL",
    "free size": "Free Size",
    "free-size": "Free Size",
    "one size": "One Size",
    "one-size": "One Size",
}

# Optional shade synonyms activated only when the target colour exists in the active catalogue
CONDITIONAL_COLOUR_SYNONYMS: Dict[str, str] = {
    "violet": "purple",
    "lavender": "purple",
    "baingani": "purple",
    "jamuni": "purple",
    "plum": "purple",
    "mauve": "purple",
    "turquoise": "teal",
    "aqua": "teal",
    "firozi": "teal",
    "tangerine": "orange",
    "saffron": "orange",
    "santra": "orange",
    "narangi": "orange",
    "apricot": "peach",
    "crimson": "maroon",
    "indigo": "navy",
}

# Number words (English + Hinglish) used for both sizes and budgets
UNIT_WORDS: Dict[str, float] = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "ek": 1, "do": 2, "teen": 3, "char": 4, "chaar": 4, "paanch": 5, "panch": 5,
    "chhe": 6, "che": 6, "saat": 7, "sat": 7, "aath": 8, "ath": 8,
    "nau": 9, "das": 10, "gyarah": 11, "gyaarah": 11, "barah": 12, "baarah": 12, "terah": 13,
    "chaudah": 14, "pandrah": 15, "pandra": 15, "solah": 16, "satrah": 17, "atharah": 18,
    "unnees": 19, "unnis": 19, "bees": 20, "pachees": 25, "pachis": 25,
    "tees": 30, "battis": 32, "chautis": 34, "paintees": 35, "chhatis": 36,
    "adtees": 38, "adtis": 38, "chalis": 40, "byalis": 42, "bayalis": 42,
    "chawalis": 44, "pachas": 50, "pachaas": 50, "saath": 60, "sattar": 70, "assi": 80, "nabbe": 90,
}

TENS_WORDS: Dict[str, int] = {
    "twenty": 20, "thirty": 30, "forty": 40, "fourty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}

SCALE_WORDS: Dict[str, int] = {
    "hundred": 100, "sau": 100, "so": 100, "सौ": 100,
    "thousand": 1000, "grand": 1000, "hazaar": 1000, "hazar": 1000, "hajaar": 1000, "हज़ार": 1000, "हजार": 1000,
}

FRACTION_PREFIXES: Dict[str, float] = {
    "dedh": 1.5,   # 1.5x
    "dhai": 2.5,   # 2.5x
    "saadhe": 0.5, # +0.5 before unit
    "sadhe": 0.5,
    "saade": 0.5,
    "sade": 0.5,
    "sawa": 0.25,
}

SHOE_NUMERIC_SIZES: Set[str] = {str(n) for n in range(3, 15)}
JEANS_NUMERIC_SIZES: Set[str] = {str(n) for n in range(24, 49, 2)}
APPAREL_NUMERIC_SIZES: Set[str] = {str(n) for n in range(36, 49)}
ALL_NUMERIC_SIZES: Set[str] = SHOE_NUMERIC_SIZES | JEANS_NUMERIC_SIZES | APPAREL_NUMERIC_SIZES

SIZE_PRE_CUES = {"size", "uk", "us", "eu", "waist", "kamar", "naap"}
SIZE_POST_CUES = {"uk", "us", "eu", "waist", "kamar", "naap", "size", "number"}

BUDGET_PRE_CUES = {
    "under", "below", "within", "max", "maximum", "upto", "rs", "rupees", "inr",
    "budget", "around", "about", "approx", "approximately", "spending", "₹", "$",
}
BUDGET_PRE_PHRASES = {
    ("less", "than"),
    ("lower", "than"),
    ("not", "more", "than"),
    ("no", "more", "than"),
    ("not", "higher", "than"),
    ("no", "higher", "than"),
    ("not", "greater", "than"),
    ("no", "greater", "than"),
    ("not", "costlier", "than"),
    ("no", "costlier", "than"),
    ("not", "exceeding"),
    ("not", "above"),
    ("not", "over"),
    ("capped", "at"),
    ("limit", "is"),
    ("limited", "to"),
    ("budget", "is"),
    ("under", "rs"),
    ("below", "rs"),
    ("within", "rs"),
    ("up", "to"),
    ("at", "most"),
    ("max", "of"),
}
BUDGET_POST_CUES = {"tak", "rupees", "rs", "inr", "bucks", "तक"}
BUDGET_POST_PHRASES = {
    ("ke", "andar"),
    ("se", "kam"),
    ("se", "neeche"),
    ("or", "less"),
    ("or", "below"),
    ("or", "lower"),
}

MIN_BUDGET_PRE_CUES = {"above", "over", "min", "minimum", "exceeding"}
MIN_BUDGET_PRE_PHRASES = {
    ("more", "than"),
    ("greater", "than"),
    ("higher", "than"),
    ("at", "least"),
    ("not", "less", "than"),
    ("not", "below"),
    ("not", "under"),
    ("minimum", "of"),
    ("min", "of"),
    ("starting", "from"),
    ("starts", "from"),
}
MIN_BUDGET_POST_PHRASES = {
    ("se", "zyada"),
    ("se", "zyaada"),
    ("se", "jyada"),
    ("se", "upar"),
    ("or", "more"),
    ("and", "above"),
    ("and", "up"),
}

EXCLUSION_PRE_CUES = {"not", "except", "excluding", "without", "minus", "bina", "avoid"}
EXCLUSION_PRE_PHRASES = {
    ("other", "than"),
    ("apart", "from"),
    ("anything", "but"),
    ("all", "but"),
}

RETRACTION_PREFIXES = {
    "any", "whatever", "skip", "drop", "remove", "ignore", "clear", "forget", "no",
}
RETRACTION_PHRASES = {
    ("never", "mind"),
    ("doesnt", "matter"),
    ("doesn't", "matter"),
    ("no", "matter"),
}
RETRACTION_SLOT_MAP = {
    "colour": "colour",
    "color": "colour",
    "shade": "colour",
    "size": "size",
    "fit": "size",
    "waist": "size",
    "brand": "brand",
    "company": "brand",
    "label": "brand",
    "budget": "price",
    "price": "price",
    "limit": "price",
    "cost": "price",
    "range": "price",
}

CORRECTION_SINGLE = {
    "oops", "sorry", "actually", "wait", "nahi", "nahin", "nah", "nope", "nai",
    "matlab", "rather", "cancel", "instead", "balki", "badal", "badlo", "rephrase", "forget",
    "misspoke", "revise", "amend", "rewind", "uff", "pardon",
    "नहीं",
}
CORRECTION_PHRASES = {
    ("no", "no"),
    ("i", "mean"),
    ("i", "meant"),
    ("make", "that"),
    ("make", "it"),
    ("make", "this"),
    ("change", "that"),
    ("change", "it"),
    ("change", "to"),
    ("switch", "to"),
    ("or", "rather"),
    ("scratch", "that"),
    ("scratch", "it"),
    ("cancel", "that"),
    ("wait", "no"),
    ("wrong", "one"),
    ("on", "second", "thought"),
    ("on", "reflection"),
    ("come", "to", "think", "of", "it"),
    ("galti", "se"),
    ("pardon", "me"),
    ("revise", "that"),
    ("amend", "that"),
}

LATE_CONSTRAINT_PHRASES = {
    ("also",),
    ("and",),
    ("aur",),
    ("plus",),
    ("oh", "and"),
    ("one", "more", "thing"),
    ("make", "sure"),
    ("has", "to", "be"),
    ("aur", "haan"),
    ("ek", "aur", "baat"),
}

# Closing / trailing discourse phrases that never precede a filter change or correction
CLOSING_PREFIXES: List[Tuple[str, ...]] = [
    ("if",),
    ("hai",),
    ("for", "a"),
    ("for", "an"),
    ("for", "the"),
    ("for", "my"),
    ("for", "office"),
    ("for", "work"),
    ("for", "college"),
    ("for", "gym"),
    ("for", "gifting"),
    ("for", "party"),
    ("for", "parties"),
    ("for", "travel"),
    ("for", "daily"),
    ("for", "dad"),
    ("for", "mom"),
    ("for", "brother"),
    ("for", "sister"),
    ("for", "friend"),
    ("as",),
    ("asap",),
    ("jaldi",),
    ("need",),
    ("nothing",),
    ("please",),
    ("thanks",),
    ("thank",),
    ("chahiye",),
    ("चाहिए",),
    ("milega",),
    ("मिलेगा",),
    ("batao",),
    ("dikhao",),
    ("hai", "kya"),
]

# Tokens that commonly open a mid-request self-correction (never commit while trailing on these)
CORRECTION_OPENERS = {
    "i", "make", "no", "or", "change", "wait", "sorry", "actually", "oops",
    "matlab", "nahi", "nahin", "rather", "mean", "meant", "oh", "hmm", "um",
    "uh", "err", "well", "instead", "not", "galti", "rehne", "scratch",
    "cancel", "switch", "nah", "nope", "nai", "balki", "badal", "badlo",
    "forget", "rephrase", "misspoke", "revise", "amend", "rewind", "uff", "pardon", "नहीं",
}

# Post-slot suffixes that belong to the just-parsed value ("size 8 UK", "800 rupees", "M size")
SLOT_SUFFIX_WORDS = {
    "uk", "us", "eu", "size", "naap", "kamar", "number", "rs", "rupees", "inr",
    "brand", "colour", "color", "ka", "ki", "ke", "wala", "wali", "wale",
    "tak", "se", "kam",
}

# Prepositions / cue words that introduce another filter rather than a closing tail
FILTER_INTRODUCERS = {
    "under", "below", "within", "max", "maximum", "upto", "up", "to", "less", "more",
    "than", "budget", "price", "rs", "rupees", "inr", "in", "by", "from",
    "of", "with", "only", "size", "uk", "us", "eu", "waist", "and", "also", "aur",
    "plus", "haan", "ek", "above", "over", "min", "minimum", "between",
    "except", "excluding", "without", "bina", "at", "most", "least",
    "exceeding", "approx", "approximately", "spending",
}

# Common non-slot words (>= 5 chars) that must never trigger fuzzy matching
NON_FUZZY_WORDS = {
    "please", "thanks", "thank", "brother", "sister", "wedding", "office", "college",
    "nothing", "flashy", "budget", "within", "below", "under", "above", "between",
    "change", "actually", "sorry", "cancel", "switch", "instead", "rather", "number",
    "hundred", "thousand", "twenty", "thirty", "forty", "fifty", "sixty", "seventy",
    "eighty", "ninety", "eleven", "twelve", "thirteen", "fourteen", "fifteen",
    "sixteen", "seventeen", "eighteen", "nineteen", "chahiye", "milega", "dikhao",
    "bhaiya", "aapke", "mujhe", "hazaar", "hazar", "hajaar", "pandrah", "pandra",
    "satrah", "gyaarah", "baarah", "saadhe", "sadhe", "saade", "sade", "fourty",
    "badal", "badlo", "balki", "forget", "rephrase", "looking", "casual",
    "running", "formal", "pair", "rupees", "daily", "travel", "party", "gifting",
    "colour", "color", "brand", "price", "minimum", "except", "excluding", "without",
    "cotton", "linen", "denim", "leather", "suede", "canvas", "nylon", "fleece",
    "printed", "striped", "solid", "plain", "checked", "regular", "relaxed",
    "oversized", "fitted", "waterproof", "wireless", "bluetooth", "gaming",
    "festive", "ethnic", "everyday", "monsoon", "summer", "winter", "sporty",
    "stylish", "durable", "comfortable", "lightweight", "breathable",
    "affordable", "cheap", "cheapest", "premium", "pencil", "laptop",
    "short", "shorts", "hooded", "sleeve", "sleeves", "shoes", "track", "pants",
    "shall", "smile", "smell", "store", "order", "check", "could", "would",
    "should", "right", "first", "thing", "today", "maybe", "think", "guess",
    "these", "those", "their", "about", "other", "which", "where", "there",
    "looks", "clean", "exact", "still", "never", "every", "hello", "world",
    "happy", "money", "three", "seven", "eight", "third", "second",
    "already", "parked", "outside", "hurts", "hurting", "lower",
    "water", "shirt", "shirts", "khakis", "skirt", "skirts", "trouser", "trousers",
    "jacket", "jackets", "sweater", "sweaters", "jumper", "jumpers",
    "earphone", "earphones", "headphone", "headphones", "slipper", "slippers",
    "sandal", "sandals", "sneaker", "sneakers", "trainer", "trainers",
    "loafer", "loafers", "blazer", "blazers", "pyjama", "pyjamas",
    "saree", "sarees", "kurta", "kurtas", "wallet", "wallets",
    "tumbler", "tumblers", "flask", "flasks", "drape", "drapes",
    "bedlinen", "sleepwear", "nightwear", "footwear", "sportswear",
}


def clean_token(raw: str) -> str:
    """Normalize a surface word for matching while preserving currency/k-suffix/decimals."""
    s = raw.strip().lower()
    s = s.strip(",.!?;:\"'()[]{}")
    if s.endswith("/-"):
        s = s[:-2]
    return s


GLUED_SIZE_RE = re.compile(
    r"^(?:(?:uk|us|eu|size|waist)[-_]?(\d{1,2}(?:\.\d+)?)|size[-_]?(xxs|2xs|xs|s|m|l|xl|1xl|xxl|2xl|3xl|xxxl|4xl|5xl|small|medium|large)|(xxs|2xs|xs|s|m|l|xl|1xl|xxl|2xl|3xl|xxxl|4xl|5xl|small|medium|large)[-_]?sized?|(\d{2})w)$"
)
RANGE_DASH_RE = re.compile(
    r"^(?:rs\.?|inr|₹|\$)?(\d+(?:\.\d+)?)(k?)[-_](?:rs\.?|inr|₹|\$)?(\d+(?:\.\d+)?)(k?)$"
)
HESITATION_FILLERS = {"uh", "um", "erm", "like"}
NON_FUZZY_4_DEL = {
    "good", "show", "shop", "shot", "pick", "link", "like", "give", "made", "make",
    "from", "only", "want", "need", "have", "that", "this", "with", "what", "when",
    "will", "wear", "work", "warm", "wide", "high", "less", "more", "most", "much",
    "very", "just", "over", "near", "best", "fine", "cool", "soft", "dark", "deep",
    "pale", "pure", "tone", "real", "look", "find", "pull", "grab", "send", "help",
    "kind", "mind", "back", "side", "home", "room", "gift", "sale", "week", "year",
    "time", "fast", "soon", "asap", "also", "then", "than", "here", "each", "both",
    "some", "many", "such", "same", "else", "even", "well", "park", "cars", "card",
    "bags", "coat", "suit", "gown", "jean", "shoe", "sock", "boot", "tops", "polo",
    "tees", "hats", "item", "guys", "dear", "boss", "mate", "open", "shut", "goes",
    "mean", "word", "last", "next", "once", "wait", "oops", "grey", "navy", "blue",
    "pink", "gold", "cyan", "teal", "plum", "mint", "size", "your", "mine", "ours",
    "does", "done", "keep", "take", "tell", "love", "care", "free", "easy", "half",
}
GLUED_BUDGET_RE = re.compile(
    r"^(?:under|below|within|max|upto)[-_]?(?:rs\.?|inr|₹|\$)?([\d,]+(?:\.\d+)?)(k?)$"
)
GLUED_MIN_BUDGET_RE = re.compile(
    r"^(?:above|over|min|minimum)[-_]?(?:rs\.?|inr|₹|\$)?([\d,]+(?:\.\d+)?)(k?)$"
)


def parse_number_phrase(tokens: List[str], start: int) -> Optional[Tuple[int, int]]:
    """Try to parse a numeric or word-based number starting at `start`.

    Returns (value_int, end_idx_exclusive) or None.
    Handles:
      - ₹1500, ₹1,700, 2,500, 1500
      - 0.8k, 1.5k, 9k
      - forty five hundred (4500), two thousand five hundred (2500), fifteen hundred (1500)
      - dhai hazaar (2500), saadhe teen hazaar (3500), pandrah sau (1500), paanch hazaar (5000)
      - standalone number words (eight -> 8, thirty two -> 32)
    """
    n = len(tokens)
    if start >= n:
        return None
    tok = tokens[start]

    # Currency-prefixed/suffixed or plain digits / 'k' shorthand
    stripped = re.sub(r"^(?:rs\.?|inr|₹|\$)", "", tok)
    stripped = re.sub(r"(?:rs\.?|inr)$", "", stripped).replace(",", "")
    m_k = re.fullmatch(r"(\d+(?:\.\d+)?)k", stripped)
    if m_k:
        return int(round(float(m_k.group(1)) * 1000)), start + 1

    m_num = re.fullmatch(r"\d+(?:\.\d+)?", stripped)
    if m_num:
        val = float(stripped)
        idx = start + 1
        if idx < n and tokens[idx] in SCALE_WORDS:
            val *= SCALE_WORDS[tokens[idx]]
            idx += 1
            # e.g. "2 thousand 5 hundred"
            if idx < n:
                sub = parse_number_phrase(tokens, idx)
                if sub and sub[0] < 1000:
                    val += sub[0]
                    idx = sub[1]
        return int(round(val)), idx

    # Word-based numbers (English & Hindi)
    idx = start
    total = 0.0
    current = 0.0
    consumed = False

    # Check standalone Hindi fraction ("dedh", "dhai") + scale ("hazaar"/"sau")
    if tok in ("dedh", "dhai"):
        frac = FRACTION_PREFIXES[tok]
        if idx + 1 < n and tokens[idx + 1] in SCALE_WORDS:
            return int(round(frac * SCALE_WORDS[tokens[idx + 1]])), idx + 2
        return None

    # Check "saadhe <unit> <scale>" e.g. "saadhe teen hazaar" -> 3.5 * 1000
    if tok in ("saadhe", "sadhe", "saade", "sade", "sawa"):
        add = FRACTION_PREFIXES[tok]
        if idx + 1 < n and tokens[idx + 1] in UNIT_WORDS:
            base = UNIT_WORDS[tokens[idx + 1]] + add
            if idx + 2 < n and tokens[idx + 2] in SCALE_WORDS:
                return int(round(base * SCALE_WORDS[tokens[idx + 2]])), idx + 3
        return None

    prev_kind = ""
    while idx < n:
        w = tokens[idx]
        if w in UNIT_WORDS:
            if prev_kind == "unit":
                break
            current += UNIT_WORDS[w]
            consumed = True
            prev_kind = "unit"
            idx += 1
        elif w in TENS_WORDS:
            if prev_kind in ("unit", "tens"):
                break
            current += TENS_WORDS[w]
            consumed = True
            prev_kind = "tens"
            idx += 1
        elif w in SCALE_WORDS:
            if w == "so" and current == 0:
                break
            scale = SCALE_WORDS[w]
            if current == 0:
                current = 1
            if scale == 1000:
                total += current * 1000
                current = 0
                consumed = True
                prev_kind = "scale"
                idx += 1
            else:  # 100 ("forty five hundred" -> 4500); nothing attaches after "hundred"
                total += current * 100
                current = 0
                consumed = True
                prev_kind = "scale"
                idx += 1
                break
        elif (
            w == "and"
            and consumed
            and idx + 3 < n
            and tokens[idx + 1] == "a"
            and tokens[idx + 2] == "half"
            and tokens[idx + 3] in SCALE_WORDS
        ):
            total += (current + 0.5) * SCALE_WORDS[tokens[idx + 3]]
            current = 0
            consumed = True
            prev_kind = "scale"
            idx += 4
        elif w == "and" and consumed and total > 0 and idx + 1 < n and (
            tokens[idx + 1] in UNIT_WORDS or tokens[idx + 1] in TENS_WORDS
        ):
            prev_kind = "and"
            idx += 1
        else:
            break

    if not consumed:
        return None
    return int(round(total + current)), idx


@dataclass
class ParseState:
    """Current incremental interpretation of a partial shopping request."""

    raw_words: List[str] = field(default_factory=list)
    tokens: List[str] = field(default_factory=list)
    filters: Dict[str, Optional[object]] = field(
        default_factory=lambda: {
            "category": None,
            "colour": None,
            "size": None,
            "brand": None,
            "max_price": None,
            "min_price": None,
        }
    )
    excluded: Dict[str, Set[str]] = field(default_factory=dict)
    in_correction: bool = False
    in_late_constraint: bool = False
    in_closing: bool = False
    in_tail: bool = False
    twist_done: bool = False
    open_phrase: bool = False
    trailing_blocker: bool = False
    pending_number: bool = False
    last_update_step: int = 0

    def active_filters(self) -> Dict[str, object]:
        return {k: v for k, v in self.filters.items() if v is not None}


def _damerau_le1(a: str, b: str) -> bool:
    """Return True if a and b are within Damerau-Levenshtein edit distance 1."""
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        diffs = [idx for idx in range(la) if a[idx] != b[idx]]
        if len(diffs) == 1:
            return True
        return (
            len(diffs) == 2
            and diffs[1] == diffs[0] + 1
            and a[diffs[0]] == b[diffs[1]]
            and a[diffs[1]] == b[diffs[0]]
        )
    if la > lb:
        a, b = b, a
        la, lb = lb, la
    i = j = 0
    seen_diff = False
    while i < la and j < lb:
        if a[i] != b[j]:
            if seen_diff:
                return False
            seen_diff = True
            j += 1
        else:
            i += 1
            j += 1
    return True


def _collapse_repeats(word: str) -> str:
    """Collapse consecutive identical letters for stretched-typo matching."""
    return re.sub(r"(.)\1+", r"\1", word)


def _prev_non_hesitation(tokens: List[str], idx: int, count: int = 3) -> List[str]:
    """Return up to `count` tokens strictly before `idx`, skipping speech hesitations."""
    out: List[str] = []
    j = idx - 1
    while j >= 0 and len(out) < count:
        if tokens[j] and tokens[j] not in HESITATION_FILLERS:
            out.append(tokens[j])
        j -= 1
    out.reverse()
    return out


def _singular_forms(phrase: str) -> List[str]:
    """Generate conservative singular variants for an unseen plural category phrase."""
    words = phrase.split()
    if not words:
        return []
    last = words[-1]
    if len(last) < 4 or (len(words) == 1 and last in {"shorts", "jeans", "trousers"}) or last.endswith(("ss", "us", "is")):
        return []
    variants = []
    if last.endswith("ves") and len(last) > 4:
        variants.extend([last[:-3] + "f", last[:-3] + "fe"])
    elif last.endswith("ies") and len(last) > 4:
        variants.append(last[:-3] + "y")
    elif last.endswith(("ches", "shes", "sses", "xes", "zes")) and len(last) > 4:
        variants.append(last[:-2])
    elif last.endswith("s"):
        variants.append(last[:-1])
    return [" ".join(words[:-1] + [v]) for v in variants if v]


class StreamingNLU:
    """Incremental parser over word streams, grounded in catalogue brands & categories."""

    def __init__(
        self,
        brands: Set[str],
        categories: Set[str],
        colours: Set[str],
        numeric_sizes: Optional[Set[str]] = None,
        extra_sizes: Optional[Set[str]] = None,
        category_sizes: Optional[Dict[str, Set[str]]] = None,
    ):
        self.brand_map: Dict[str, str] = {b.lower(): b for b in brands if b}
        self.categories = {c.lower(): c for c in categories if c}
        self.colours = {c.lower(): c for c in colours if c}
        self.numeric_sizes: Set[str] = set(ALL_NUMERIC_SIZES) | (set(numeric_sizes) if numeric_sizes else set())
        self.category_sizes: Dict[str, Set[str]] = {
            k.lower(): set(v) for k, v in (category_sizes or {}).items()
        }

        # Combined phrase tables mapped to (slot_name, canonical_value).
        # Canonical catalogue categories/colours take priority over hardcoded synonyms.
        self.phrase_table: Dict[Tuple[str, ...], Tuple[str, str]] = {}
        for c in self.categories:
            self.phrase_table.setdefault(tuple(c.split()), ("category", c))
            for sing in _singular_forms(c):
                self.phrase_table.setdefault(tuple(sing.split()), ("category", c))
        for k, v in CATEGORY_SYNONYMS.items():
            if v in self.categories:
                self.phrase_table.setdefault(tuple(k.split()), ("category", v))

        for c in self.colours:
            self.phrase_table.setdefault(tuple(c.split()), ("colour", c))
        for k, v in COLOUR_SYNONYMS.items():
            target_col = "blue" if (k == "dark blue" and "navy" not in self.colours and "blue" in self.colours) else v
            if target_col in self.colours:
                self.phrase_table.setdefault(tuple(k.split()), ("colour", target_col))
        for k, v in CONDITIONAL_COLOUR_SYNONYMS.items():
            if v in self.colours:
                self.phrase_table.setdefault(tuple(k.split()), ("colour", v))

        for k, v in SIZE_SYNONYMS.items():
            self.phrase_table[tuple(k.split())] = ("size", v)
        if extra_sizes:
            for raw_sz in extra_sizes:
                raw_clean = raw_sz.strip()
                low_sz = raw_clean.lower()
                if not low_sz:
                    continue
                self.phrase_table.setdefault(tuple(low_sz.split()), ("size", raw_clean))
                self._register_unit_size_aliases(low_sz, raw_clean)
        for b_low, b_orig in self.brand_map.items():
            self.phrase_table[tuple(b_low.split())] = ("brand", b_orig)

        # Support hyphen-joined forms of 2/3-word phrases (e.g. "navy-blue", "khaki-green")
        for seg, target in list(self.phrase_table.items()):
            if len(seg) in (2, 3):
                self.phrase_table.setdefault(("-".join(seg),), target)

        self.max_phrase_len = max(len(k) for k in self.phrase_table)

        # Single-word targets (>= 5 chars) eligible for typo fallback, ordered canonical-first
        # and excluding shorthand abbreviations so "shert" maps to "shirt" rather than "tshrt"
        size_fuzzy_words = {"small", "medium", "large"}
        self.fuzzy_vocab: Dict[str, Tuple[str, str]] = {}
        for seg, target in self.phrase_table.items():
            if len(seg) == 1 and len(seg[0]) >= 5 and (
                target[0] in ("brand", "category", "colour") or seg[0] in size_fuzzy_words
            ):
                self.fuzzy_vocab[seg[0]] = target
        canonical_targets = (
            set(self.categories)
            | {s for c in self.categories for s in _singular_forms(c)}
            | set(self.colours)
            | set(self.brand_map)
        )
        shorthand_skip = {
            "tshrt", "bckpck", "sndl", "shrt", "whte", "sneekers",
            "jeens", "blak", "walet", "watc", "snkrs", "jaket", "kurthi", "kurtha",
        }
        canonical_keys = sorted(k for k in self.fuzzy_vocab if k in canonical_targets)
        other_keys = sorted(
            k for k in self.fuzzy_vocab if k not in canonical_targets and k not in shorthand_skip
        )
        self._fuzzy_keys = canonical_keys + other_keys

        # Component words of multi-word schema categories/brands (e.g. "water" in "water bottles")
        # must not be fuzzy-mangled into unrelated categories ("sweater") when exact phrase fails.
        self._schema_component_words: Set[str] = set()
        for phrase in list(self.categories) + list(self.brand_map):
            parts = phrase.split()
            if len(parts) > 1:
                for pw in parts:
                    if pw.isalpha() and len(pw) >= 4 and (pw,) not in self.phrase_table:
                        self._schema_component_words.add(pw)

        self.four_char_canon: Set[str] = {
            k for k in canonical_targets if len(k) == 4 and k.isalpha()
        }
        self.five_char_canon: Set[str] = {
            k for k in canonical_targets if len(k) == 5 and k.isalpha()
        }
        self._collapsed_vocab: Dict[str, Tuple[str, str]] = {}
        for k in canonical_keys + other_keys:
            if k.isalpha():
                ck = _collapse_repeats(k)
                if len(ck) >= 4:
                    self._collapsed_vocab.setdefault(ck, self.fuzzy_vocab[k])
        for k in self.four_char_canon:
            ck = _collapse_repeats(k)
            if len(ck) >= 4:
                tok_target = self.phrase_table.get((k,))
                if tok_target:
                    self._collapsed_vocab.setdefault(ck, tok_target)
        self._collapsed_2phrases: Dict[Tuple[str, str], Tuple[str, str]] = {}
        for seg, target in self.phrase_table.items():
            if len(seg) == 2 and all(w.isalpha() for w in seg) and len(seg[0]) >= 4 and len(seg[1]) >= 4:
                cseg = (_collapse_repeats(seg[0]), _collapse_repeats(seg[1]))
                if len(cseg[0]) >= 3 and len(cseg[1]) >= 3:
                    self._collapsed_2phrases.setdefault(cseg, target)

    def _register_unit_size_aliases(self, low_sz: str, canonical: str) -> None:
        """Map metric capacity/weight equivalents (e.g. 1L / one litre <-> 1000ml) to exact schema sizes."""
        m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(ml|l|g|kg)", low_sz)
        if not m:
            return
        num = float(m.group(1))
        unit = m.group(2)
        num_str = f"{num:g}"
        self.phrase_table.setdefault((num_str, unit), ("size", canonical))

        int_words = {
            1: ("one", "ek"), 2: ("two", "do"), 3: ("three", "teen"),
            4: ("four", "char"), 5: ("five", "paanch"), 10: ("ten", "das"),
        }
        if unit in ("ml", "l"):
            ml_val = num if unit == "ml" else num * 1000.0
            l_val = ml_val / 1000.0
            ml_int = int(round(ml_val))
            if abs(ml_val - ml_int) < 1e-6:
                self.phrase_table.setdefault((f"{ml_int}ml",), ("size", canonical))
                self.phrase_table.setdefault((str(ml_int), "ml"), ("size", canonical))
            if abs(ml_val - 250.0) < 1e-6:
                for p in (("quarter", "litre"), ("quarter", "liter"), ("0.25l",), ("0.25", "l")):
                    self.phrase_table.setdefault(p, ("size", canonical))
            elif abs(ml_val - 500.0) < 1e-6:
                for p in (
                    ("half", "litre"), ("half", "liter"),
                    ("half", "a", "litre"), ("half", "a", "liter"),
                    ("aadha", "litre"), ("aadha", "liter"),
                    ("0.5l",), ("0.5", "l"),
                ):
                    self.phrase_table.setdefault(p, ("size", canonical))
            elif abs(ml_val - 750.0) < 1e-6:
                for p in (
                    ("three", "quarter", "litre"), ("three", "quarter", "liter"),
                    ("three", "quarters", "litre"), ("three", "quarters", "liter"),
                    ("pauna", "litre"), ("0.75l",), ("0.75", "l"),
                ):
                    self.phrase_table.setdefault(p, ("size", canonical))
            elif abs(l_val - 1.5) < 1e-6:
                for p in (("1.5l",), ("1.5", "l"), ("1.5", "litre"), ("1.5", "liter"), ("dedh", "litre"), ("dedh", "liter")):
                    self.phrase_table.setdefault(p, ("size", canonical))
            elif abs(l_val - 2.5) < 1e-6:
                for p in (("2.5l",), ("2.5", "l"), ("2.5", "litre"), ("2.5", "liter"), ("dhai", "litre"), ("dhai", "liter")):
                    self.phrase_table.setdefault(p, ("size", canonical))
            if abs(l_val - round(l_val)) < 1e-6 and l_val >= 1.0:
                nl = int(round(l_val))
                for u_tok in ("litre", "liter", "litres", "liters"):
                    self.phrase_table.setdefault((str(nl), u_tok), ("size", canonical))
                    for w_tok in int_words.get(nl, ()):
                        self.phrase_table.setdefault((w_tok, u_tok), ("size", canonical))
                self.phrase_table.setdefault((f"{nl}l",), ("size", canonical))
                self.phrase_table.setdefault((str(nl), "l"), ("size", canonical))
        elif unit in ("g", "kg"):
            g_val = num if unit == "g" else num * 1000.0
            kg_val = g_val / 1000.0
            g_int = int(round(g_val))
            if abs(g_val - g_int) < 1e-6:
                self.phrase_table.setdefault((f"{g_int}g",), ("size", canonical))
                self.phrase_table.setdefault((str(g_int), "g"), ("size", canonical))
            if abs(g_val - 500.0) < 1e-6:
                for p in (("half", "kg"), ("half", "kilo"), ("half", "a", "kg"), ("0.5kg",), ("0.5", "kg")):
                    self.phrase_table.setdefault(p, ("size", canonical))
            if abs(kg_val - round(kg_val)) < 1e-6 and kg_val >= 1.0:
                nkg = int(round(kg_val))
                for u_tok in ("kg", "kilo", "kilogram", "kilograms"):
                    self.phrase_table.setdefault((str(nkg), u_tok), ("size", canonical))
                    for w_tok in int_words.get(nkg, ()):
                        self.phrase_table.setdefault((w_tok, u_tok), ("size", canonical))
                self.phrase_table.setdefault((f"{nkg}kg",), ("size", canonical))

    def feed_word(self, state: ParseState, raw_word: str) -> ParseState:
        """Append one word and recompute the full incremental parse cleanly."""
        state.raw_words.append(raw_word)
        tok = clean_token(raw_word)
        state.tokens.append(tok)
        self._reparse(state)
        return state

    def _reparse(self, state: ParseState) -> None:
        toks = state.tokens
        raws = state.raw_words
        n = len(toks)

        filters: Dict[str, Optional[object]] = {
            "category": None,
            "colour": None,
            "size": None,
            "brand": None,
            "max_price": None,
            "min_price": None,
        }
        excluded: Dict[str, Set[str]] = {}
        in_correction = False
        in_late_constraint = False
        in_closing = False
        seen_twist = False
        twist_done = False
        open_phrase = False
        pending_number = False
        last_step = 0
        had_budget_update_at_end = False
        negate_at = -1
        last_slot_set: Optional[Tuple[str, Optional[object], str]] = None

        def _write_slot(slot: str, val: str, end_pos: int, is_negated: bool) -> None:
            nonlocal last_step, in_correction, in_late_constraint, twist_done, had_budget_update_at_end, last_slot_set
            if is_negated:
                excluded.setdefault(slot, set()).add(val)
                if filters.get(slot) == val:
                    filters[slot] = None
                last_slot_set = None
            else:
                old_val = filters.get(slot)
                if (
                    slot == "category"
                    and old_val is not None
                    and old_val != val
                    and filters.get("size") is not None
                    and str(val).lower() in self.category_sizes
                ):
                    allowed = self.category_sizes[str(val).lower()]
                    if not allowed or str(filters["size"]).lower() not in {s.lower() for s in allowed}:
                        filters["size"] = None
                filters[slot] = val
                if slot in excluded:
                    excluded[slot].discard(val)
                    if not excluded[slot]:
                        excluded.pop(slot, None)
                last_slot_set = (slot, old_val, val)
            last_step = end_pos
            in_correction = False
            in_late_constraint = False
            if seen_twist:
                twist_done = True
            had_budget_update_at_end = False

        def _write_budget(field: str, val: int, end_pos: int) -> None:
            nonlocal last_step, in_correction, in_late_constraint, twist_done, had_budget_update_at_end, last_slot_set
            filters[field] = val
            last_step = end_pos
            in_correction = False
            in_late_constraint = False
            if seen_twist:
                twist_done = True
            had_budget_update_at_end = (end_pos == n)
            last_slot_set = None

        i = 0
        while i < n:
            t = toks[i]
            if not t:
                i += 1
                continue

            # Advance last_step across slot suffixes immediately following a slot value
            if i == last_step and last_step > 0 and t in SLOT_SUFFIX_WORDS:
                last_step = i + 1
                i += 1
                continue

            if not in_closing and not in_correction and any(filters.values()):
                for cp in CLOSING_PREFIXES:
                    L = len(cp)
                    if i + L <= n and tuple(toks[i : i + L]) == cp:
                        in_closing = True
                        break
                if not in_closing and t == "for" and filters["max_price"] is not None:
                    in_closing = True
                # General "for <non-budget>" closer (e.g. "for Diwali", "for trekking")
                if not in_closing and t == "for" and i + 1 < n and last_step > 0 and i >= last_step:
                    nxt_for = toks[i + 1]
                    if (
                        nxt_for not in FILTER_INTRODUCERS
                        and nxt_for not in CORRECTION_OPENERS
                        and nxt_for not in UNIT_WORDS
                        and nxt_for not in TENS_WORDS
                        and not nxt_for.isdigit()
                        and not re.match(r"^(?:rs\.?|inr|₹|\$|\d)", raws[i + 1].lstrip().lower())
                    ):
                        in_closing = True

            # Slot retractions ("any colour", "skip size", "no budget", "never mind the brand")
            retract_start = None
            if i + 1 < n and (t, toks[i + 1]) in RETRACTION_PHRASES:
                retract_start = i + 2
            elif t in RETRACTION_PREFIXES:
                retract_start = i + 1
            if retract_start is not None and retract_start < n:
                j = retract_start + (1 if toks[retract_start] in {"the", "on", "for", "about"} and retract_start + 1 < n else 0)
                if j < n and toks[j] in RETRACTION_SLOT_MAP:
                    target_slot = RETRACTION_SLOT_MAP[toks[j]]
                    if target_slot == "price":
                        filters["max_price"] = None
                        filters["min_price"] = None
                    else:
                        filters[target_slot] = None
                        excluded.pop(target_slot, None)
                    last_step = j + 1
                    if j + 1 < n and toks[j + 1] in {"works", "limit", "filter"}:
                        last_step = j + 2
                    last_slot_set = None
                    in_correction = False
                    in_late_constraint = False
                    if seen_twist:
                        twist_done = True
                    i = last_step
                    continue

            # Post-posed refusal ("red nahi chahiye", "cotton mat dikhao") right after a slot value
            if (
                last_slot_set is not None
                and i == last_step
                and (
                    (t in {"nahi", "nahin", "nhi"} and i + 1 < n and toks[i + 1] in {"chahiye", "chaahiye", "lena", "dikhao", "mangta"})
                    or (t == "mat" and i + 1 < n and toks[i + 1] in {"dikhao", "dena", "lena"})
                )
            ):
                l_slot, l_old, l_new = last_slot_set
                filters[l_slot] = l_old
                excluded.setdefault(l_slot, set()).add(l_new)
                last_slot_set = None
                last_step = i + 2
                i += 2
                continue

            # Negation / exclusion cues ("not red", "except black", "other than size M", "not in blue")
            if i + 1 < n and (t, toks[i + 1]) in EXCLUSION_PRE_PHRASES:
                negate_at = i + 2
                in_closing = False
                i += 2
                continue
            if t in EXCLUSION_PRE_CUES and not (
                t == "not"
                and i + 1 < n
                and toks[i + 1] in {"more", "less", "below", "under", "higher", "greater", "costlier", "exceeding", "above", "over"}
            ):
                negate_at = i + 1
                in_closing = False
                i += 1
                continue
            if i == negate_at and t in {"size", "colour", "color", "brand", "in"}:
                negate_at = i + 1
                i += 1
                continue

            corr_hit = False
            for L in (5, 4, 3, 2):
                if i + L <= n and tuple(toks[i : i + L]) in CORRECTION_PHRASES:
                    in_correction = True
                    in_closing = False
                    seen_twist = True
                    twist_done = False
                    i += L
                    corr_hit = True
                    break
            if corr_hit:
                continue

            if t in CORRECTION_SINGLE:
                in_correction = True
                in_closing = False
                seen_twist = True
                twist_done = False
                i += 1
                continue

            if t == "no":
                is_no_budget = (
                    (i + 2 < n and toks[i + 1] in {"more", "higher", "greater", "costlier"} and toks[i + 2] == "than")
                    or (i + 1 < n and toks[i + 1] in {"matter", "rush", "exceeding"})
                )
                if not is_no_budget:
                    in_correction = True
                    in_closing = False
                    seen_twist = True
                    twist_done = False
                    i += 1
                    continue

            for lp in LATE_CONSTRAINT_PHRASES:
                L = len(lp)
                if i + L <= n and tuple(toks[i : i + L]) == lp:
                    # Single conjunctions ("and", "aur", "plus") count as late additions
                    # only once at least 2 slots are already established
                    if L > 1 or lp[0] == "also" or sum(v is not None for v in filters.values()) >= 2:
                        in_late_constraint = True
                        seen_twist = True
                        twist_done = False
                        break

            matched_phrase = False
            for L in range(min(self.max_phrase_len, n - i), 0, -1):
                seg = tuple(toks[i : i + L])
                if seg in self.phrase_table:
                    if seg == ("lower",) and i + 1 < n and toks[i + 1] in {"than", "back", "price", "budget", "limit", "end"}:
                        continue
                    if (
                        seg in {("denim",), ("jean",)}
                        and i + 1 < n
                        and toks[i + 1] in {
                            "short", "shorts", "half", "quarter", "jacket", "jackets",
                            "skirt", "skirts", "shirt", "shirts", "top", "tops", "vest",
                            "cap", "caps", "hat", "hats", "bag", "bags", "blazer", "blazers",
                            "coat", "coats", "overcoat", "shoe", "shoes", "boot", "boots",
                            "dress", "dresses", "dungaree", "dungarees", "overall", "overalls",
                        }
                    ):
                        continue
                    slot, val = self.phrase_table[seg]
                    _write_slot(slot, val, i + L, i == negate_at)
                    i += L
                    matched_phrase = True
                    break
                if L == 2 and t.isalpha() and toks[i + 1].isalpha():
                    cseg = (_collapse_repeats(t), _collapse_repeats(toks[i + 1]))
                    if cseg in self._collapsed_2phrases:
                        slot, val = self._collapsed_2phrases[cseg]
                        _write_slot(slot, val, i + 2, i == negate_at)
                        i += 2
                        matched_phrase = True
                        break
                    if toks[i + 1] in {"large", "small"} and _damerau_le1(t, "extra"):
                        _write_slot("size", "XL" if toks[i + 1] == "large" else "XS", i + 2, i == negate_at)
                        i += 2
                        matched_phrase = True
                        break
            if (
                not matched_phrase
                and t.isalpha()
                and t not in NON_FUZZY_WORDS
                and t not in self._schema_component_words
            ):
                ct = _collapse_repeats(t)
                if ct in self._collapsed_vocab:
                    slot, val = self._collapsed_vocab[ct]
                    _write_slot(slot, val, i + 1, i == negate_at)
                    i += 1
                    matched_phrase = True
            if matched_phrase:
                continue

            # Glued size/budget/range tokens ("uk9", "30w", "small-sized", "under2k", "500-1500")
            if "-" in t or "_" in t or any(ch.isdigit() for ch in t):
                m_rng = RANGE_DASH_RE.fullmatch(t)
                if m_rng:
                    v_lo = float(m_rng.group(1)) * (1000.0 if m_rng.group(2) == "k" else 1.0)
                    v_hi = float(m_rng.group(3)) * (1000.0 if m_rng.group(4) == "k" else 1.0)
                    has_cur_or_k = bool(
                        m_rng.group(2) or m_rng.group(4)
                        or re.match(r"^(?:rs\.?|inr|₹|\$)", raws[i].lstrip().lower())
                    )
                    if (v_lo >= 100 or has_cur_or_k) and 0 < v_lo <= v_hi:
                        filters["min_price"] = int(round(v_lo))
                        _write_budget("max_price", int(round(v_hi)), i + 1)
                        i += 1
                        continue

                m_gsz = GLUED_SIZE_RE.fullmatch(t)
                if m_gsz:
                    w_num = m_gsz.group(4)
                    raw_sz = m_gsz.group(1) or m_gsz.group(2) or m_gsz.group(3)
                    canon_sz = None
                    if w_num and 24 <= int(w_num) <= 48:
                        canon_sz = w_num
                    elif raw_sz:
                        canon_sz = SIZE_SYNONYMS.get(
                            raw_sz,
                            raw_sz.upper() if raw_sz in {"xxs", "2xs", "xs", "s", "m", "l", "xl", "xxl", "2xl", "3xl", "xxxl", "4xl", "5xl"} else None,
                        )
                        if canon_sz is None and (raw_sz in self.numeric_sizes or re.fullmatch(r"\d{1,2}(?:\.\d+)?", raw_sz)):
                            canon_sz = raw_sz
                    if canon_sz:
                        _write_slot("size", canon_sz, i + 1, i == negate_at)
                        i += 1
                        continue

                m_gbd = GLUED_BUDGET_RE.fullmatch(t)
                if m_gbd:
                    num_val = float(m_gbd.group(1).replace(",", "")) * (1000.0 if m_gbd.group(2) == "k" else 1.0)
                    _write_budget("max_price", int(round(num_val)), i + 1)
                    i += 1
                    continue

                m_gmin = GLUED_MIN_BUDGET_RE.fullmatch(t)
                if m_gmin:
                    num_val = float(m_gmin.group(1).replace(",", "")) * (1000.0 if m_gmin.group(2) == "k" else 1.0)
                    _write_budget("min_price", int(round(num_val)), i + 1)
                    i += 1
                    continue

            num_res = None if (i + 3 <= n and tuple(toks[i : i + 3]) == ("one", "more", "thing")) else parse_number_phrase(toks, i)
            if num_res is not None:
                val, end_i = num_res
                nxt1 = toks[end_i] if end_i < n else ""
                if nxt1 in {"am", "pm", "o'clock", "oclock"}:
                    i = end_i + 1
                    continue

                prev_ctx = _prev_non_hesitation(toks, i, 3)
                prev1 = prev_ctx[-1] if len(prev_ctx) >= 1 else ""
                prev2 = tuple(prev_ctx[-2:]) if len(prev_ctx) >= 2 else ()
                prev3 = tuple(prev_ctx[-3:]) if len(prev_ctx) >= 3 else ()
                nxt2 = tuple(toks[end_i : end_i + 2]) if end_i + 2 <= n else ()

                min_post_negated = (
                    nxt2 in {("se", "zyada"), ("se", "zyaada"), ("se", "jyada"), ("se", "upar")}
                    and end_i + 2 < n
                    and toks[end_i + 2] in {"nahi", "nahin", "nhi", "na", "mat"}
                )
                raw_low = raws[i].lstrip().lower()
                has_currency = (
                    bool(re.match(r"^(?:rs\.?|inr|₹|\$)", raw_low))
                    or bool(re.search(r"\d(?:rs\.?|inr)$", toks[i]))
                    or prev1 in {"rs", "rupees", "inr", "₹", "$"}
                )
                has_k = bool(re.fullmatch(r"\d+(?:\.\d+)?k", toks[i].lstrip("₹$").replace(",", "")))
                has_budget_pre = (
                    prev1 in BUDGET_PRE_CUES
                    or prev2 in BUDGET_PRE_PHRASES
                    or prev3 in BUDGET_PRE_PHRASES
                    or has_currency
                    or has_k
                )
                has_budget_post = nxt1 in BUDGET_POST_CUES or nxt2 in BUDGET_POST_PHRASES or min_post_negated
                is_neg_upper = (
                    prev2 in {("not", "exceeding"), ("not", "above"), ("not", "over"), ("no", "above"), ("no", "over")}
                    or prev3 in {
                        ("no", "more", "than"), ("not", "more", "than"),
                        ("no", "higher", "than"), ("not", "higher", "than"),
                        ("no", "greater", "than"), ("not", "greater", "than"),
                        ("no", "costlier", "than"), ("not", "costlier", "than"),
                    }
                )
                is_range_start = prev1 in {"between", "from"} and (val >= 100 or has_currency or has_k or nxt1 in {"and", "to"})
                is_range_end = (
                    filters["min_price"] is not None
                    and (i - last_step) <= 3
                    and all(toks[j] in {"and", "to"} or toks[j] in HESITATION_FILLERS for j in range(last_step, i))
                    and prev1 in {"and", "to"}
                    and (val >= 100 or has_currency or has_k)
                )
                has_min_pre = (
                    not is_neg_upper
                    and (
                        prev1 in MIN_BUDGET_PRE_CUES
                        or prev2 in MIN_BUDGET_PRE_PHRASES
                        or prev3 in MIN_BUDGET_PRE_PHRASES
                        or is_range_start
                    )
                )
                has_min_post = (not min_post_negated) and (nxt2 in MIN_BUDGET_POST_PHRASES or nxt1 == "onwards")
                prev_sentence_end = i > 0 and raws[i - 1].rstrip().endswith((".", "!", "?"))
                has_size_pre = prev1 in SIZE_PRE_CUES and not prev_sentence_end
                has_size_post = nxt1 in SIZE_POST_CUES
                strong_size_post = nxt1 in {"uk", "us", "eu", "waist", "number"} and 1 <= val <= 60 and not has_currency and not has_k

                # Preserve decimal sizes (e.g. "7.5", "8.5") when present in numeric_sizes or explicit size cues
                tok_num = re.sub(r"^(?:rs\.?|inr|₹|\$)", "", toks[i]).replace(",", "")
                is_decimal_size = (
                    "." in tok_num
                    and bool(re.fullmatch(r"\d{1,2}\.\d+", tok_num))
                    and end_i == i + 1
                    and not has_budget_pre
                    and not has_budget_post
                    and not has_min_pre
                    and not has_min_post
                    and (tok_num in self.numeric_sizes or has_size_pre or has_size_post)
                )
                sval = tok_num if is_decimal_size else str(val)
                # Voice/ASR disambiguation: "10"/"ten colour|shade" when schema has "tan"
                if (
                    "tan" in self.colours
                    and t in {"10", "ten"}
                    and end_i == i + 1
                    and not has_budget_pre
                    and not has_min_pre
                    and (
                        nxt1 in {"colour", "color", "shade", "hue", "tone"}
                        or (prev1 == "in" and nxt1 not in {"uk", "us", "eu", "size", "k"})
                    )
                ):
                    _write_slot("colour", "tan", end_i, i == negate_at)
                    i = end_i
                    continue

                # English "tees" (= t-shirts) vs Hindi "tees" (= 30): only treat bare "tees" as 30
                # when directly cued as a size/budget number and not after an explicit letter size.
                if t == "tees" and end_i == i + 1:
                    hindi_tees_cued = (
                        has_budget_pre
                        or prev1 in {"size", "waist", "kamar", "naap", "number"}
                        or nxt1 in {"waist", "kamar", "naap", "number", "tak", "rupees", "rs", "inr"}
                    )
                    if not hindi_tees_cued or filters.get("size") is not None:
                        i = end_i
                        continue

                explicit_numeric = (has_size_pre or has_size_post) and (
                    sval in self.numeric_sizes or (1 <= val <= 60)
                )
                if strong_size_post or ((explicit_numeric or is_decimal_size) and not has_budget_pre and not has_min_pre):
                    _write_slot("size", sval, end_i, i == negate_at)
                elif is_range_end:
                    _write_budget("max_price", val, end_i)
                elif has_min_pre or has_min_post:
                    _write_budget("min_price", val, end_i)
                elif has_budget_pre or has_budget_post or val >= 100:
                    eff_end = end_i + 3 if min_post_negated else end_i
                    _write_budget("max_price", val, eff_end)
                    end_i = eff_end
                elif sval in self.numeric_sizes:
                    cat_cur = filters.get("category")
                    cat_allows = True
                    if cat_cur and str(cat_cur).lower() in self.category_sizes:
                        allowed = self.category_sizes[str(cat_cur).lower()]
                        cat_allows = bool(allowed) and sval.lower() in {s.lower() for s in allowed}
                    if cat_allows:
                        if end_i == n and not toks[i].isdigit():
                            pending_number = True
                        else:
                            _write_slot("size", sval, end_i, i == negate_at)

                i = end_i
                continue

            # Conservative 4-char typos: adjacent swap ("nvay", "grye") or non-stopword 1-deletion ("beie")
            if len(t) == 4 and t not in NON_FUZZY_WORDS and t.isalpha():
                t_sorted = sorted(t)
                matched_4 = next(
                    (k for k in sorted(self.four_char_canon) if sorted(k) == t_sorted and _damerau_le1(t, k)),
                    None,
                )
                if matched_4 is None and t not in NON_FUZZY_4_DEL:
                    matched_4 = next(
                        (k for k in sorted(self.five_char_canon) if _damerau_le1(t, k)),
                        None,
                    )
                if matched_4 is not None and (matched_4,) in self.phrase_table:
                    slot, val = self.phrase_table[(matched_4,)]
                    _write_slot(slot, val, i + 1, i == negate_at)
                    i += 1
                    continue

            # Fuzzy typo fallback for unseen misspellings (>=5 chars: "geans", "shert", "Strido", "meduim")
            if (
                len(t) >= 5
                and t not in NON_FUZZY_WORDS
                and t not in self._schema_component_words
                and t.isalpha()
            ):
                matched_key = next((k for k in self._fuzzy_keys if _damerau_le1(t, k)), None)
                if matched_key is None:
                    close = difflib.get_close_matches(t, self._fuzzy_keys, n=1, cutoff=0.79)
                    matched_key = close[0] if close else None
                if matched_key is not None:
                    slot, val = self.fuzzy_vocab[matched_key]
                    if (
                        slot == "category"
                        and val == "shirts"
                        and i > 0
                        and toks[i - 1] in {"tee", "t"}
                        and not in_correction
                        and "t-shirts" in self.categories
                    ):
                        val = "t-shirts"
                    _write_slot(slot, val, i + 1, i == negate_at)

            i += 1

        # Guard open compound budget phrases at stream end ("under five" -> "...hundred",
        # "below two thousand" -> "...five hundred", "saadhe teen" -> "...hazaar")
        last_tok = toks[-1] if toks else ""
        is_bare_english_tees = last_tok == "tees" and (
            len(toks) < 2
            or toks[-2] not in {"size", "waist", "kamar", "naap", "under", "below", "within", "max", "upto"}
        )
        if (
            (last_tok in UNIT_WORDS and not is_bare_english_tees)
            or last_tok in TENS_WORDS
            or last_tok in {"thousand", "hazaar", "hazar", "hajaar"}
            or last_tok in FRACTION_PREFIXES
        ) and not last_tok.isdigit():
            open_phrase = True
        if last_tok in {"dark", "light", "extra", "double", "triple", "half", "quarter", "denim", "jean", "above", "over", "min", "minimum", "between", "least", "except", "excluding", "without", "bina"}:
            open_phrase = True
        if n >= 2 and toks[-2] == "between" and filters["min_price"] is not None and filters["max_price"] is None:
            open_phrase = True

        # Check trailing pause punctuation (comma/period/semicolon/colon) at or after last_step
        ends_pause = bool(raws and raws[-1].rstrip().endswith((".", ",", ";", ":")))
        paused_since_slot = any(
            rw.rstrip().endswith((".", ",", ";", ":"))
            for rw in raws[max(0, last_step - 1) :]
        )
        is_opener = last_tok in CORRECTION_OPENERS
        is_intro = (
            last_tok in FILTER_INTRODUCERS
            or (last_tok == "for" and filters["max_price"] is None and not in_closing)
        )
        trailing_blocker = pending_number or open_phrase or is_opener or is_intro or ends_pause

        gap = n - last_step
        in_tail = (
            any(filters.values())
            and not in_correction
            and not in_late_constraint
            and not trailing_blocker
            and (in_closing or (gap >= 2 and last_step > 0 and not paused_since_slot))
        )

        state.filters = filters
        state.excluded = excluded
        state.in_correction = in_correction
        state.in_late_constraint = in_late_constraint
        state.in_closing = in_closing
        state.in_tail = in_tail
        state.twist_done = (
            twist_done
            and not in_correction
            and not in_late_constraint
            and not trailing_blocker
        )
        state.open_phrase = open_phrase
        state.trailing_blocker = trailing_blocker
        state.pending_number = pending_number
        state.last_update_step = last_step
