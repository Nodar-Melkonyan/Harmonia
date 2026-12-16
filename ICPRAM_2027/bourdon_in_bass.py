"""
Pattern: Regular Bourdon
Detects extended notes (drone/pedal) in the bass voice while the middle voice moves,
WITHOUT the top voice also holding a long note.

Requirements:
- Bass (P3) holds a single note for extended duration
- Middle voice (P2) has at least 3 note movements during this time
- Bass note duration ≥ 1/2 (half note = 2 beats)
- No top-voice (P1) note of duration ≥ 1/2 overlaps the bass note. Such bass
  notes are the "relative bourdon" territory and are skipped entirely (they are
  neither counted nor included in the denominator). Only applies when the song
  has 3+ voices.

Feature value = (bourdon sequences / total eligible bass notes) × 100
"""
from typing import Dict, List
from base_analyzer import BaseAnalyzer

class RegularBourdonAnalyzer(BaseAnalyzer):
    """
    Analyzes regular bourdon (drone/pedal) in the bass voice
    
    Bourdon = bass holds one note while the middle voice moves and the top voice
    does not hold a long note at the same time
    """
    
    def __init__(self, exclude_long_top: bool = True):
        super().__init__()
        self.pattern_name = 'regular_bourdon'
        self.min_bass_duration = 2.0  # 1/2 note (half note in 4/4)
        self.min_middle_movements = 3  # Minimum movements in middle voice
        # True: skip bass notes overlapped by a long (>= min_bass_duration) top-voice
        # note. False: legacy behaviour (top voice ignored).
        self.exclude_long_top = exclude_long_top
    
    def analyze_file(self, xml_path: str) -> Dict:
        """
        Analyze regular bourdon in the bass voice
        
        Args:
            xml_path: Path to MusicXML file
            
        Returns:
            Dictionary with:
            - pattern_name: Identifier for this pattern
            - file_name: Name of analyzed file
            - bourdon_count: Number of bourdon instances found
            - eligible_bass_notes: Total long bass notes checked
            - bourdon_percent: (bourdon_count / eligible_bass_notes) × 100
            - feature_value: Bourdon percent for ML
        """
        parsed = self.parse_xml_file(xml_path)
        
        if 'error' in parsed:
            return parsed
        
        parts = parsed['parts']
        part_ids = list(parts.keys())
        
        # Need at least 2 voices (bass and middle)
        if len(part_ids) < 2:
            return {
                'error': 'Need at least 2 voices for bourdon analysis',
                'file_name': parsed['file_name'],
                'pattern_name': self.pattern_name
            }
        
        # Get bass (P3 or P2 if only 2 voices)
        top_voice = []
        if len(part_ids) >= 3:
            # 3 voices: bass is P3
            top_voice = parts[part_ids[0]]     # P1
            middle_voice = parts[part_ids[1]]  # P2
            bass_voice = parts[part_ids[2]]    # P3
        else:
            # 2 voices: bass is P2
            middle_voice = parts[part_ids[0]]  # P1
            bass_voice = parts[part_ids[1]]    # P2
        
        # Find bourdon instances
        bourdon_info = self._find_bourdon_instances(
            bass_voice, middle_voice, top_voice if self.exclude_long_top else []
        )
        
        bourdon_count = bourdon_info['bourdon_count']
        eligible_bass_notes = bourdon_info['eligible_bass_notes']
        
        # Calculate percentage
        bourdon_percent = (bourdon_count / eligible_bass_notes * 100) if eligible_bass_notes > 0 else 0
        
        # Calculate normalized value for ML (0-1 range)
        bourdon_normalized = bourdon_percent / 100
        
        return {
            'pattern_name': self.pattern_name,
            'file_name': parsed['file_name'],
            'bourdon_count': bourdon_count,
            'eligible_bass_notes': eligible_bass_notes,
            'bourdon_percent': bourdon_percent,
            'min_bass_duration': '1/2 note',
            'min_middle_movements': self.min_middle_movements,
            'skipped_long_top': bourdon_info['skipped_long_top'],
            'exclude_long_top': self.exclude_long_top,
            'feature_value': bourdon_normalized  # For ML/t-SNE
        }
    
    def _find_bourdon_instances(
        self,
        bass_voice: List[Dict],
        middle_voice: List[Dict],
        top_voice: List[Dict] = None
    ) -> Dict:
        """
        Find instances where bass holds a long note while middle voice moves
        
        Args:
            bass_voice: Bass notes
            middle_voice: Middle voice notes
            
        Returns:
            Dictionary with bourdon_count and eligible_bass_notes
        """
        bourdon_count = 0
        eligible_bass_notes = 0
        skipped_long_top = 0
        top_voice = top_voice or []
        
        # Check each bass note
        for bass_note in bass_voice:
            # Only check bass notes that are long enough (≥ 1/2)
            if bass_note['duration'] < self.min_bass_duration:
                continue
            
            # Skip bass notes that a long top-voice note overlaps (relative bourdon)
            if self._overlaps_long_note(bass_note, top_voice):
                skipped_long_top += 1
                continue
            
            eligible_bass_notes += 1
            
            # Count how many middle voice notes occur during this bass note
            middle_movements = self._count_movements_during_bass_note(
                bass_note,
                middle_voice
            )
            
            # If middle voice has at least 3 movements, this is a bourdon
            if middle_movements >= self.min_middle_movements:
                bourdon_count += 1
        
        return {
            'bourdon_count': bourdon_count,
            'eligible_bass_notes': eligible_bass_notes,
            'skipped_long_top': skipped_long_top
        }
    
    def _count_movements_during_bass_note(
        self,
        bass_note: Dict,
        middle_voice: List[Dict]
    ) -> int:
        """
        Count how many middle voice notes occur during a bass note
        
        Args:
            bass_note: The bass note being held
            middle_voice: All middle voice notes
            
        Returns:
            Number of middle voice note movements during bass note
        """
        bass_start = bass_note['start_time']
        bass_end = bass_note['end_time']
        
        movement_count = 0
        
        for middle_note in middle_voice:
            middle_start = middle_note['start_time']
            middle_end = middle_note['end_time']
            
            # Check if middle note overlaps with bass note
            # (starts before bass ends AND ends after bass starts)
            if middle_start < bass_end and middle_end > bass_start:
                movement_count += 1
        
        return movement_count

    def _overlaps_long_note(self, bass_note: Dict, voice: List[Dict]) -> bool:
        """True if any note in `voice` with duration >= min_bass_duration overlaps
        bass_note (same overlap test as relative_bourdon.py)."""
        for note in voice:
            if note['duration'] < self.min_bass_duration:
                continue
            if note['start_time'] < bass_note['end_time'] and note['end_time'] > bass_note['start_time']:
                return True
        return False
