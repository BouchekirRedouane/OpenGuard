



class HardPrivacyGuard:
    def __init__(self, model, language, labels, allowed_values, hidden_values, use_faker) -> None:
        self.model = model
        self.language = language
        self.labels = labels
        self.allowed_values = set(allowed_values)
        self.hidden_values = set(hidden_values)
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
        entities = []

        for ent in doc.ents:
            if ent.text in self.allowed_values:
                continue
            if ent.text in self.hidden_values or ent.label_ in self.labels:
                entities.append((ent.text, ent.start_char, ent.end_char, ent.label_))

        return entities

    def privacy_validate(self, value):
        sensitive_entities = self.privacy_detector(value)
        if sensitive_entities:
            return False, f'Privacy information detected: {sensitive_entities}'
        return True, value

    def mask_privacy_data(self, value):
        # First: Mask hidden values directly (they have the highest priority)
        masked_text = value
        sensitive_data_info = []
        is_privacy_violated = False

        # Mask hidden values
        for hidden in self.hidden_values:
            if not hidden.strip():  # Skip empty strings
                continue
            if hidden in masked_text:
                masked_text = masked_text.replace(hidden, "[OpenGuard_HIDDEN_VALUE]")
                is_privacy_violated = True
                sensitive_data_info.append((hidden, "HIDDEN_VALUE", "[OpenGuard_HIDDEN_VALUE]"))  # Store masked entity info

        # Then: Mask named entities, considering allowed values
        sensitive_entities = self.privacy_detector(value)
        for text, _, _, label in sensitive_entities:
            # Skip masking if value is allowed and NOT hidden
            if text in self.allowed_values and text not in self.hidden_values:
                continue
            fake_data = self._generate_fake_data(label) if self.use_faker else f"[OpenGuard_REDACTED_{label}]"
            new_masked_text = masked_text.replace(text, fake_data)

            if new_masked_text != masked_text:
                masked_text = new_masked_text
                is_privacy_violated = True
                # Only include the entity, label, and the new masked value in sensitive_data_info
                sensitive_data_info.append((text, label, fake_data))  # Store masked entity info

        # Return True if any privacy-sensitive information was detected, False otherwise
        
        return is_privacy_violated, masked_text, sensitive_data_info