"""
Pattern 7: Quint-Non-Accord Parallelism (5/9)
Analyzes cases where a fifth + ninth structure is maintained
across 3+ consecutive movements in all three voices

Requirements:
- P3 (bass) to P2 (middle): perfect fifth (7 semitones)
- P3 (bass) to P1 (top): major ninth (14 semitones)
- Only notes with duration ≥ 1/8 are counted

Feature value = (moments in valid sequences / total_moments) × 100
Consecutive identical chords inside a run are flattened to one moment first.
"""
from typing import Dict, List
from base_analyzer import BaseAnalyzer
from sequence_utils import find_runs

class QuintNonAccordAnalyzer(BaseAnalyzer):
    """
    Analyzes quint-non-accord (5/9) parallelism across all three voices
    
    Quint-non-accord structure (measured from bass P3):
    - Bass to Middle (P3→P2): 7 semitones (perfect fifth)
    - Bass to Top (P3→P1): 14 semitones (major ninth)
    
    This creates a suspended ninth harmony
    """
    
    def __init__(self, collapse_repeats: bool = True):
        super().__init__()
        # True: consecutive identical steps inside a run collapse to one before the
        # >= 3 rule. False: legacy behaviour.
        self.collapse_repeats = collapse_repeats
        self.pattern_name = 'quint_non_accord'
        self.min_duration_beats = 0.5  # 1/8 note in quarter note beats
    
    def analyze_file(self, xml_path: str) -> Dict:
        """
        Analyze quint-non-accord (5/9) parallelism across three voices
        
        Args:
            xml_path: Path to MusicXML file
            
        Returns:
            Dictionary with:
            - pattern_name: Identifier for this pattern
            - file_name: Name of analyzed file
            - quint_non_accord_sequences: Number of 3+ moment sequences
            - moments_in_sequences: Total moments within sequences
            - total_moments: Total three-voice moments analyzed
            - sequences_percent: (sequences / total_moments) × 100
            - feature_value: Sequences percent for ML
        """
        parsed = self.parse_xml_file(xml_path)
        
        if 'error' in parsed:
            return parsed
        
        parts = parsed['parts']
        part_ids = list(parts.keys())
        
        # MUST have 3 voices
        if len(part_ids) < 3:
            return {
                'error': 'Need exactly 3 voices for quint-non-accord analysis',
                'file_name': parsed['file_name'],
                'pattern_name': self.pattern_name
            }
        
        # Get three voices: P1 (top), P2 (middle), P3 (bass)
        top_voice = parts[part_ids[0]]
        middle_voice = parts[part_ids[1]]
        bass_voice = parts[part_ids[2]]
        
        # Filter out notes shorter than 1/8
        top_voice_filtered = [n for n in top_voice if n['duration'] >= self.min_duration_beats]
        middle_voice_filtered = [n for n in middle_voice if n['duration'] >= self.min_duration_beats]
        bass_voice_filtered = [n for n in bass_voice if n['duration'] >= self.min_duration_beats]
        
        # Find simultaneous three-voice moments
        quint_non_accord_moments = self._find_three_voice_moments(
            bass_voice_filtered,
            middle_voice_filtered,
            top_voice_filtered
        )
        
        # Analyze sequences
        sequence_info = self._analyze_sequences(quint_non_accord_moments, min_length=3)
        
        total_moments = len(quint_non_accord_moments)
        
        # Numerator = flattened moments inside valid sequences (like octal/quintal)
        sequences_percent = (sequence_info['moments_in_sequences'] / total_moments * 100) if total_moments > 0 else 0
        
        sequences_normalized = sequences_percent / 100
        return {
            'pattern_name': self.pattern_name,
            'file_name': parsed['file_name'],
            'quint_non_accord_sequences': sequence_info['sequence_count'],
            'moments_in_sequences': sequence_info['moments_in_sequences'],
            'total_moments': total_moments,
            'sequences_percent': sequences_percent,
            'raw_moments_in_sequences': sequence_info['raw_moments_in_sequences'],
            'collapse_repeats': self.collapse_repeats,
            'min_note_duration': '1/8',
            'feature_value': sequences_normalized  # For ML/t-SNE
        }
    
    def _find_three_voice_moments(
        self,
        bass_voice: List[Dict],
        middle_voice: List[Dict],
        top_voice: List[Dict]
    ) -> List[Dict]:
        """
        Find moments where all three voices sound simultaneously
        and check if they form a quint-non-accord (5/9)
        
        Args:
            bass_voice: Filtered bass notes (P3)
            middle_voice: Filtered middle notes (P2)
            top_voice: Filtered top notes (P1)
            
        Returns:
            List of dictionaries with quint-non-accord information
        """
        moments = []
        
        i, j, k = 0, 0, 0  # Pointers for bass, middle, top
        
        while i < len(bass_voice) and j < len(middle_voice) and k < len(top_voice):
            bass_note = bass_voice[i]
            middle_note = middle_voice[j]
            top_note = top_voice[k]
            
            # Find overlap of all three voices
            overlap_start = max(
                bass_note['start_time'],
                middle_note['start_time'],
                top_note['start_time']
            )
            overlap_end = min(
                bass_note['end_time'],
                middle_note['end_time'],
                top_note['end_time']
            )
            
            # If all three notes overlap
            if overlap_start < overlap_end:
                # Calculate intervals from bass (P3)
                bass_to_middle = abs(middle_note['midi'] - bass_note['midi'])
                bass_to_top = abs(top_note['midi'] - bass_note['midi'])
                
                # Check if it forms a quint-non-accord:
                # - Bass to Middle: 7 semitones (perfect fifth)
                # - Bass to Top: 14 semitones (major ninth)
                is_quint_non_accord = (bass_to_middle == 7) and (bass_to_top == 14)
                
                moment_info = {
                    'measure': bass_note['measure'],
                    'overlap_start': overlap_start,
                    'overlap_end': overlap_end,
                    'overlap_duration': overlap_end - overlap_start,
                    'bass_midi': bass_note['midi'],
                    'middle_midi': middle_note['midi'],
                    'top_midi': top_note['midi'],
                    'bass_to_middle_interval': bass_to_middle,
                    'bass_to_top_interval': bass_to_top,
                    'is_quint_non_accord': is_quint_non_accord,
                    'bass_note': bass_note['pitch_name'],
                    'middle_note': middle_note['pitch_name'],
                    'top_note': top_note['pitch_name']
                }
                
                moments.append(moment_info)
            
            # Move pointer for the note that ends first
            end_times = [
                (bass_note['end_time'], 0),
                (middle_note['end_time'], 1),
                (top_note['end_time'], 2)
            ]
            end_times.sort()
            
            # Move the pointer(s) for notes that end first
            if end_times[0][1] == 0:
                i += 1
            if end_times[0][1] == 1:
                j += 1
            if end_times[0][1] == 2:
                k += 1
            
            # If multiple notes end at the same time, advance those pointers too
            if len(end_times) > 1 and end_times[0][0] == end_times[1][0]:
                if end_times[1][1] == 0:
                    i += 1
                elif end_times[1][1] == 1:
                    j += 1
                else:
                    k += 1
        
        return moments
    
    def _analyze_sequences(
        self,
        moments: List[Dict],
        min_length: int = 3
    ) -> Dict:
        """
        Analyze sequences where 3+ consecutive moments maintain quint-non-accord structure
        
        Args:
            moments: List of three-voice moments
            min_length: Minimum sequence length (default: 3)
            
        Returns:
            Dictionary with:
            - sequence_count: Number of sequences found
            - moments_in_sequences: Total moments within all sequences
        """
        # Runs of consecutive chord moments; identical (bass, middle, top) MIDI
        # triplets next to each other collapse to a single step.
        runs = find_runs(
            moments,
            matches=lambda m: m['is_quint_non_accord'],
            key=lambda m: (m['bass_midi'], m['middle_midi'], m['top_midi']),
            min_length=min_length,
            collapse_repeats=self.collapse_repeats,
        )

        return {
            'sequence_count': len(runs),
            # flattened steps inside valid sequences (== raw count if collapse off)
            'moments_in_sequences': sum(r['length'] for r in runs),
            'raw_moments_in_sequences': sum(r['raw_length'] for r in runs),
        }
