"""
Pattern: Chord Frequency - Quarter-Fifth (4/5)
Detects how often quarter-fifth chord structure appears

Requirements:
- P3 (bass) to P2 (middle): 5 semitones (perfect 4th)
- P3 (bass) to P1 (top): 7 semitones (perfect 5th)
- All three notes must be ≥ 1/4 duration (quarter note)

Feature value = (quarter-fifth moments / total 3-voice moments with ≥1/4 notes) × 100
"""
from typing import Dict, List
from base_analyzer import BaseAnalyzer

class QuarterFifthChordAnalyzer(BaseAnalyzer):
    """
    Analyzes frequency of quarter-fifth chord (4/5) structure
    
    Quarter-fifth chord structure (measured from bass P3):
    - Bass to Middle (P3→P2): 5 semitones (perfect 4th)
    - Bass to Top (P3→P1): 7 semitones (perfect 5th)
    """
    
    def __init__(self):
        super().__init__()
        self.pattern_name = 'quarter_fifth_chord'
        self.min_duration = 1.0  # 1/4 note (quarter note in 4/4)
    
    def analyze_file(self, xml_path: str) -> Dict:
        """
        Analyze quarter-fifth chord frequency
        
        Args:
            xml_path: Path to MusicXML file
            
        Returns:
            Dictionary with:
            - pattern_name: Identifier for this pattern
            - file_name: Name of analyzed file
            - quarter_fifth_count: Number of quarter-fifth chord moments
            - total_moments: Total 3-voice moments with ≥1/4 notes
            - quarter_fifth_percent: Percentage
            - feature_value: For ML/t-SNE
        """
        parsed = self.parse_xml_file(xml_path)
        
        if 'error' in parsed:
            return parsed
        
        parts = parsed['parts']
        part_ids = list(parts.keys())
        
        # MUST have 3 voices
        if len(part_ids) < 3:
            return {
                'error': 'Need exactly 3 voices for quarter-fifth chord analysis',
                'file_name': parsed['file_name'],
                'pattern_name': self.pattern_name
            }
        
        # Get three voices: P1 (top), P2 (middle), P3 (bass)
        top_voice = parts[part_ids[0]]
        middle_voice = parts[part_ids[1]]
        bass_voice = parts[part_ids[2]]
        
        # Filter notes ≥ 1/4 duration
        top_voice_filtered = [n for n in top_voice if n['duration'] >= self.min_duration]
        middle_voice_filtered = [n for n in middle_voice if n['duration'] >= self.min_duration]
        bass_voice_filtered = [n for n in bass_voice if n['duration'] >= self.min_duration]
        
        # Find all 3-voice moments
        chord_moments = self._find_three_voice_moments(
            bass_voice_filtered,
            middle_voice_filtered,
            top_voice_filtered
        )
        
        # Count quarter-fifth chords
        quarter_fifth_count = sum(1 for moment in chord_moments if moment['is_quarter_fifth'])
        total_moments = len(chord_moments)
        
        # Calculate percentage
        quarter_fifth_percent = (quarter_fifth_count / total_moments * 100) if total_moments > 0 else 0
        
        quarter_fifth_normalized = quarter_fifth_percent / 100
        return {
            'pattern_name': self.pattern_name,
            'file_name': parsed['file_name'],
            'quarter_fifth_count': quarter_fifth_count,
            'total_moments': total_moments,
            'quarter_fifth_percent': quarter_fifth_percent,
            'min_note_duration': '1/4 note',
            'feature_value': quarter_fifth_normalized  # For ML/t-SNE
        }
    
    def _find_three_voice_moments(
        self,
        bass_voice: List[Dict],
        middle_voice: List[Dict],
        top_voice: List[Dict]
    ) -> List[Dict]:
        """
        Find moments where all three voices sound simultaneously
        and check if they form a quarter-fifth chord (4/5)
        
        Args:
            bass_voice: Filtered bass notes (P3)
            middle_voice: Filtered middle notes (P2)
            top_voice: Filtered top notes (P1)
            
        Returns:
            List of dictionaries with chord information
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
                
                # Check if it forms a quarter-fifth chord:
                # - Bass to Middle: 5 semitones (perfect 4th)
                # - Bass to Top: 7 semitones (perfect 5th)
                is_quarter_fifth = (bass_to_middle == 5) and (bass_to_top == 7)
                
                moment_info = {
                    'measure': bass_note['measure'],
                    'overlap_start': overlap_start,
                    'overlap_end': overlap_end,
                    'overlap_duration': overlap_end - overlap_start,
                    'bass_to_middle_interval': bass_to_middle,
                    'bass_to_top_interval': bass_to_top,
                    'is_quarter_fifth': is_quarter_fifth,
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
