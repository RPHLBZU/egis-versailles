from enum import Enum
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
import re
from langchain_core.documents import Document

class ContentType(Enum):
    EVENT = "event"
    TICKET_PRICING = "ticket_pricing"
    GUIDED_VISIT = "guided_visit"
    PALACE_LOCATION = "palace_location"
    GARDEN_LOCATION = "garden_location"
    HISTORICAL_PERSON = "historical_person"
    COLLECTION = "collection"
    GENERAL_CULTURAL = "general_cultural"
    PRACTICAL_INFO = "practical_info"

@dataclass
class ClassificationResult:
    content_type: ContentType
    confidence: float
    metadata: Dict[str, Any]
    keywords: List[str]

class ContentClassifier:
    def __init__(self):
        self.classification_patterns = {
            ContentType.EVENT: {
                "keywords": [
                    "exposition", "spectacle", "concert", "ballet", "opéra", "événement",
                    "programmation", "saison", "représentation", "gala", "festival",
                    "grandes eaux", "jardins musicaux", "nocturne", "sérénade"
                ],
                "patterns": [
                    r"du?\s+\d{1,2}\s+(janvier|février|mars|avril|mai|juin|juillet|août|septembre|octobre|novembre|décembre)",
                    r"\d{1,2}h\d{2}",
                    r"(à partir de|dès le|jusqu'au|du\s+\d+\s+au\s+\d+)",
                    r"(réservation|billets?|tarifs?)"
                ]
            },
            ContentType.TICKET_PRICING: {
                "keywords": [
                    "tarif", "prix", "billet", "euros?", "€", "gratuit", "réduction",
                    "abonnement", "coupe-file", "réserver", "billetterie", "entrée"
                ],
                "patterns": [
                    r"\d+\s*€",
                    r"à partir de \d+",
                    r"(gratuit|payant)",
                    r"(plein tarif|tarif réduit)"
                ]
            },
            ContentType.GUIDED_VISIT: {
                "keywords": [
                    "visite guidée", "conférencier", "guide", "accompagné", "commenté",
                    "petit groupe", "sur réservation", "durée", "parcours"
                ],
                "patterns": [
                    r"visite\s+(guidée|commentée)",
                    r"avec\s+un\s+conférencier",
                    r"durée\s*:\s*\d+",
                    r"groupe de \d+"
                ]
            },
            ContentType.PALACE_LOCATION: {
                "keywords": [
                    "appartement", "salon", "galerie", "chapelle", "opéra", "chambre",
                    "cabinet", "escalier", "cour", "aile", "salle", "château"
                ],
                "patterns": [
                    r"appartement\s+(du|de la|des)",
                    r"(salon|galerie|salle)\s+(de|des|du)",
                    r"(grand|petit)\s+appartement"
                ]
            },
            ContentType.GARDEN_LOCATION: {
                "keywords": [
                    "jardin", "bosquet", "parterre", "bassin", "fontaine", "orangerie",
                    "trianon", "hameau", "parc", "allée", "bosquet", "perspective"
                ],
                "patterns": [
                    r"(jardin|jardins)\s+(à la française|anglais)",
                    r"(grand|petit)\s+trianon",
                    r"bosquet\s+(de|des)"
                ]
            },
            ContentType.HISTORICAL_PERSON: {
                "keywords": [
                    "Louis XIV", "Louis XV", "Louis XVI", "Marie-Antoinette", "Madame de Pompadour",
                    "Madame du Barry", "Le Nôtre", "Mansart", "Gabriel", "roi", "reine", "dauphin"
                ],
                "patterns": [
                    r"Louis\s+(XIV|XV|XVI)",
                    r"Marie-Antoinette",
                    r"(roi|reine)\s+(de France)"
                ]
            },
            ContentType.COLLECTION: {
                "keywords": [
                    "œuvre", "tableau", "sculpture", "mobilier", "collection", "acquisition",
                    "restauration", "conservation", "musée", "galerie", "portrait"
                ],
                "patterns": [
                    r"collection(s?)\s+(du|de)",
                    r"\d+\s+œuvres?",
                    r"(peinture|sculpture|mobilier)"
                ]
            },
            ContentType.PRACTICAL_INFO: {
                "keywords": [
                    "horaire", "ouvert", "fermé", "accès", "transport", "parking",
                    "contact", "téléphone", "adresse", "plan", "itinéraire"
                ],
                "patterns": [
                    r"\d{1,2}h\d{2}\s*à\s*\d{1,2}h\d{2}",
                    r"ouvert\s+(de|du)",
                    r"fermé\s+le"
                ]
            }
        }

    def classify_content(self, document: Document) -> ClassificationResult:
        text = document.page_content.lower()
        metadata = document.metadata
        
        scores = {}
        matched_keywords = {}
        
        for content_type, rules in self.classification_patterns.items():
            score = 0
            keywords = []
            
            # Keyword matching
            for keyword in rules["keywords"]:
                if keyword.lower() in text:
                    score += 1
                    keywords.append(keyword)
            
            # Pattern matching
            for pattern in rules["patterns"]:
                matches = re.findall(pattern, text, re.IGNORECASE)
                score += len(matches) * 2  # Patterns weighted higher
            
            scores[content_type] = score
            matched_keywords[content_type] = keywords
        
        # Special scoring for structured metadata
        if "actualites" in metadata.get("url", ""):
            scores[ContentType.EVENT] += 3
        if "billets-tarifs" in metadata.get("url", ""):
            scores[ContentType.TICKET_PRICING] += 5
        
        best_type = max(scores, key=scores.get)
        confidence = scores[best_type] / max(sum(scores.values()), 1)
        
        # Extract structured information based on type
        extracted_metadata = self._extract_metadata(text, best_type)
        
        return ClassificationResult(
            content_type=best_type,
            confidence=confidence,
            metadata=extracted_metadata,
            keywords=matched_keywords[best_type]
        )
    
    def _extract_metadata(self, text: str, content_type: ContentType) -> Dict[str, Any]:
        metadata = {}
        
        if content_type == ContentType.EVENT:
            # Extract dates
            date_patterns = [
                r"du?\s+(\d{1,2})\s+(janvier|février|mars|avril|mai|juin|juillet|août|septembre|octobre|novembre|décembre)",
                r"(\d{1,2})\s+et\s+(\d{1,2})\s+(janvier|février|mars|avril|mai|juin|juillet|août|septembre|octobre|novembre|décembre)"
            ]
            for pattern in date_patterns:
                matches = re.findall(pattern, text, re.IGNORECASE)
                if matches:
                    metadata["dates"] = matches
            
            # Extract times
            time_matches = re.findall(r"(\d{1,2}h\d{2})", text)
            if time_matches:
                metadata["times"] = time_matches
        
        elif content_type == ContentType.TICKET_PRICING:
            # Extract prices
            price_matches = re.findall(r"(\d+)\s*€", text)
            if price_matches:
                metadata["prices"] = [int(p) for p in price_matches]
            
            # Extract pricing keywords
            if "gratuit" in text:
                metadata["free"] = True
            if "réduction" in text:
                metadata["discount_available"] = True
        
        return metadata

def classify_documents(documents: List[Document]) -> List[tuple[Document, ClassificationResult]]:
    classifier = ContentClassifier()
    results = []
    
    for doc in documents:
        classification = classifier.classify_content(doc)
        results.append((doc, classification))
    
    return results