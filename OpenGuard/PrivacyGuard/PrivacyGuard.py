import fitz
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

class PrivacyGuard:
    def __init__(self, model, language, labels, allowed_values, hidden_values, use_faker) -> None:
        self.model = model
        self.language = language
        self.labels = labels
        self.allowed_values = allowed_values
        self.hidden_values = hidden_values
        self.use_faker = use_faker

        self._load_dependencies()
        self._initialize_spacy()
        self.fake = self._initialize_faker() if use_faker else None

    def _load_dependencies(self):
        if self.model == "spacy":
            try:
                import spacy
            except ImportError:
                raise ImportError('Install spacy using: pip install spacy')
        else:
            raise ValueError('Unsupported model')

    def _initialize_spacy(self):
        if self.language == "en" and self.model == "spacy":
            try:
                import spacy
                self.nlp = spacy.load("en_core_web_sm")
            except ImportError:
                raise ImportError('Install spacy using: python -m spacy download en_core_web_sm')
        else:
            raise ValueError('Unsupported language')

    def _initialize_faker(self):
        try:
            from faker import Faker
            return Faker()
        except ImportError:
            raise ImportError('Install faker using: pip install faker')

    def _generate_fake_data(self, label):
        fake_data_generators = {
            "PERSON": self.fake.name,
            "GPE": self.fake.city,
            "ORG": self.fake.company,
            "DATE": self.fake.date,
            "TIME": self.fake.time,
            "MONEY": lambda: f"{self.fake.currency_code()} {self.fake.currency_amount()}",
            "LOC": self.fake.city,
            "NORP": self.fake.company_suffix,
            "FAC": self.fake.address,
            "LAW": lambda: "[FAKE_LEGAL_DOC]",
            "PRODUCT": self.fake.word,
            "EVENT": self.fake.bs,
            "LANGUAGE": self.fake.language_name,
            "CARDINAL": self.fake.random_number,
            "ORDINAL": self.fake.random_number,
            "PERCENT": lambda: f"{self.fake.random_int(min=1, max=100)}%",
            "QUANTITY": self.fake.random_number
        }
        return fake_data_generators.get(label, lambda: "[FAKE_DATA]")()

    def get_labels(self):
        labels = self.nlp.get_pipe("ner").labels
        return f'''
            {labels} 
              ->  CARDINAL: Numerical values that do not fall under other types.
              ->  EVENT: Named events, including historical events, conferences, and sports events.
              ->  FAC: Buildings, airports, highways, bridges, etc. (physical facilities).
              ->  GPE: Countries, cities, and other geopolitical entities (Governmental or Political Entities).
              ->  LANGUAGE: Any named human language.
              ->  LAW: Legal documents and laws.
              ->  LOC: Non-GPE locations, such as mountain ranges, bodies of water, etc.
              ->  MONEY: Monetary values, including units.
              ->  NORP: Nationalities, religious groups, or political groups.
              ->  ORDINAL: Ordinal numbers, like first, second, etc.
              ->  ORG: Organizations, companies, institutions, agencies.
              ->  PERCENT: Percentage values.
              ->  PERSON: Named individuals.
              ->  PRODUCT: Products, including vehicles, gadgets, and software.
              ->  QUANTITY: Measurable quantities (other than time, money, or percentages).
              ->  TIME: Times smaller than a day, such as "2 PM" or durations like "three hours".
              ->  WORK_OF_ART: Titles of books, songs, movies, or other creative works.
        '''


    def define_label(self, labels):
        self.labels = labels

    def privacy_detector(self, value):
        doc = self.nlp(value)
        return [(ent.text, ent.start_char, ent.end_char, ent.label_) for ent in doc.ents if ent.label_ in self.labels]

    def privacy_validate(self, value):
        sensitive_entities = self.privacy_detector(value)
        if sensitive_entities:
            return False, f'Privacy information detected: {sensitive_entities}'
        return True, value

    def mask_privacy_data(self, value):
        sensitive_info = self.privacy_detector(value)
        masked_prompt = value

        for text, _, _, label in sensitive_info:
            fake_data = self._generate_fake_data(label) if self.use_faker else "[REDACTED]"
            masked_prompt = masked_prompt.replace(text, fake_data)

        return masked_prompt

    def mask_privacy_data_doc(self, input_doc_path, output_doc_path):
        doc = fitz.open(input_doc_path)
        c = canvas.Canvas(output_doc_path, pagesize=letter)

        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            text = page.get_text()
            masked_text = self.mask_privacy_data(text)

            # Adjust the coordinates as needed
            c.drawString(72, 750, masked_text)
            c.showPage()

        c.save()
        return output_doc_path
