# Text frontend: espeak phonemization + StyleTTS2 symbol table.
# Token pipeline copied from the official kittentts package (Apache-2.0) so that
# PyTorch and ONNX inference receive identical input_ids.
import re


class TextCleaner:
    def __init__(self):
        _pad = "$"
        _punctuation = ';:,.!?¡¿—…"«»"" '
        _letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
        _letters_ipa = "ɑɐɒæɓʙβɔɕçɗɖðʤəɘɚɛɜɝɞɟʄɡɠɢʛɦɧħɥʜɨɪʝɭɬɫɮʟɱɯɰŋɳɲɴøɵɸθœɶʘɹɺɾɻʀʁɽʂʃʈʧʉʊʋⱱʌɣɤʍχʎʏʑʐʒʔʡʕʢǀǁǂǃˈˌːˑʼʴʰʱʲʷˠˤ˞↓↑→↗↘'̩'ᵻ"
        symbols = [_pad] + list(_punctuation) + list(_letters) + list(_letters_ipa)
        self.word_index_dictionary = {s: i for i, s in enumerate(symbols)}

    def __call__(self, text):
        return [self.word_index_dictionary[c] for c in text if c in self.word_index_dictionary]


def basic_english_tokenize(text):
    return re.findall(r"\w+|[^\w\s]", text)


class TextFrontend:
    """text -> input_ids, exactly as kittentts prepares ONNX inputs."""

    def __init__(self, language="en-us"):
        import espeakng_loader
        import os
        from phonemizer.backend.espeak.wrapper import EspeakWrapper
        EspeakWrapper.set_library(espeakng_loader.get_library_path())
        os.environ["ESPEAK_DATA_PATH"] = espeakng_loader.get_data_path()
        import phonemizer
        self.phonemizer = phonemizer.backend.EspeakBackend(
            language=language, preserve_punctuation=True, with_stress=True,
        )
        self.cleaner = TextCleaner()

    def phonemize(self, text: str) -> str:
        phonemes = self.phonemizer.phonemize([text])[0]
        return " ".join(basic_english_tokenize(phonemes))

    def __call__(self, text: str):
        tokens = self.cleaner(self.phonemize(text))
        tokens.insert(0, 0)
        tokens.append(10)
        tokens.append(0)
        return tokens
