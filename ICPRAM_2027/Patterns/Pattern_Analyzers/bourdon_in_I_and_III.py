"""
Pattern: Relative Bourdon
Detects extended notes in BOTH bass and top voices while middle voice moves

Requirements:
- Bass (P3) holds a note ≥ 1/2 duration
- Top (P1) holds a note ≥ 1/2 duration
- Middle voice (P2) has at least 3 movements during this time
- Bass and top notes must overlap in time

Feature value = (relative bourdon sequences / total eligible moments) × 100
"""
from typing import Dict, List
from base_analyzer import BaseAnalyzer

class RelativeBourdonAnalyzer(BaseAnalyzer):
    """
    Analyzes relative bourdon - both bass and top hold while middle moves
    
    Relative bourdon = bass + top hold together while middle voice moves
    """
    
    def __init__(self):
        super().__init__()
        self.pattern_name = 'relative_bourdon'
        self.min_duration = 2.0  # 1/2 note (half note in 4/4)
        self.min_middle_movements = 3  # Minimum movements in middle voice
    
    def analyze_file(self, xml_path: str) -> Dict:
        """
        Analyze relative bourdon (both outer voices hold while middle moves)
        
        Args:
            xml_path: Path to MusicXML file
            
        Returns:
            Dictionary with:
            - pattern_name: Identifier for this pattern
            - file_name: Name of analyzed file
            - relative_bourdon_count: Number of relative bourdon instances
            - eligible_moments: Total eligible overlapping long notes
            - relative_bourdon_percent: Percentage
            - feature_value: For ML/t-SNE
        """
        parsed = self.parse_xml_file(xml_path)
        
        if 'error' in parsed:
            return parsed
        
        parts = parsed['parts']
        part_ids = list(parts.keys())
        
        # MUST have 3 voices for relative bourdon
        if len(part_ids) < 3:
            return {
                'error': 'Need exactly 3 voices for relative bourdon analysis',
                'file_name': parsed['file_name'],
                'pattern_name': self.pattern_name
            }
        
        # Get three voices
        top_voice = parts[part_ids[0]]     # P1
        middle_voice = parts[part_ids[1]]  # P2
        bass_voice = parts[part_ids[2]]    # P3
        
        # Find relative bourdon instances
        bourdon_info = self._find_relative_bourdon_instances(
            bass_voice,
            middle_voice,
            top_voice
        )
        
        relative_bourdon_count = bourdon_info['relative_bourdon_count']
        eligible_moments = bourdon_info['eligible_moments']
        
        # Calculate percentage
        relative_bourdon_percent = (relative_bourdon_count / eligible_moments * 100) if eligible_moments > 0 else 0
        
        relative_bourdon_normalized = relative_bourdon_percent / 100
        return {
            'pattern_name': self.pattern_name,
            'file_name': parsed['file_name'],
            'relative_bourdon_count': relative_bourdon_count,
            'eligible_moments': eligible_moments,
            'relative_bourdon_percent': relative_bourdon_percent,
            'min_note_duration': '1/2 note',
            'min_middle_movements': self.min_middle_movements,
            'feature_value': relative_bourdon_normalized  # For ML/t-SNE
        }
    
    def _find_relative_bourdon_instances(
        self,
        bass_voice: List[Dict],
        middle_voice: List[Dict],
        top_voice: List[Dict]
    ) -> Dict:
        """
        Find instances where both bass and top hold long notes while middle moves
        
        Args:
            bass_voice: Bass notes (P3)
            middle_voice: Middle voice notes (P2)
            top_voice: Top voice notes (P1)
            
        Returns:
            Dictionary with relative_bourdon_count and eligible_moments
        """
        relative_bourdon_count = 0
        eligible_moments = 0
        
        # Check each bass note
        for bass_note in bass_voice:
            # Only check long bass notes (≥ 1/2)
            if bass_note['duration'] < self.min_duration:
                continue
            
            # Find overlapping top voice notes
            overlapping_top_notes = self._find_overlapping_long_notes(
                bass_note,
                top_voice,
                self.min_duration
            )
            
            # For each overlapping long top note
            for top_note in overlapping_top_notes:
                eligible_moments += 1
                
                # Find the overlap period between bass and top
                overlap_start = max(bass_note['start_time'], top_note['start_time'])
                overlap_end = min(bass_note['end_time'], top_note['end_time'])
                
                # Count middle voice movements during this overlap
                middle_movements = self._count_movements_during_period(
                    middle_voice,
                    overlap_start,
                    overlap_end
                )
                
                # If middle has ≥3 movements during bass+top overlap, it's relative bourdon
                if middle_movements >= self.min_middle_movements:
                    relative_bourdon_count += 1
        
        return {
            'relative_bourdon_count': relative_bourdon_count,
            'eligible_moments': eligible_moments
        }
    
    def _find_overlapping_long_notes(
        self,
        reference_note: Dict,
        voice: List[Dict],
        min_duration: float
    ) -> List[Dict]:
        """
        Find notes in a voice that overlap with reference note and are long enough
        
        Args:
            reference_note: The note to check overlap against
            voice: Voice to search in
            min_duration: Minimum duration for notes
            
        Returns:
            List of overlapping long notes
        """
        overlapping = []
        
        ref_start = reference_note['start_time']
        ref_end = reference_note['end_time']
        
        for note in voice:
            # Check if note is long enough
            if note['duration'] < min_duration:
                continue
            
            # Check if notes overlap
            note_start = note['start_time']
            note_end = note['end_time']
            
            if note_start < ref_end and note_end > ref_start:
                overlapping.append(note)
        
        return overlapping
    
    def _count_movements_during_period(
        self,
        voice: List[Dict],
        period_start: float,
        period_end: float
    ) -> int:
        """
        Count how many notes occur during a time period
        
        Args:
            voice: Voice to count movements in
            period_start: Start time of period
            period_end: End time of period
            
        Returns:
            Number of note movements during period
        """
        movement_count = 0
        
        for note in voice:
            note_start = note['start_time']
            note_end = note['end_time']
            
            # Check if note overlaps with the period
            if note_start < period_end and note_end > period_start:
                movement_count += 1
        
        return movement_count
