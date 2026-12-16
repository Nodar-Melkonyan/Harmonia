"""
Pattern 5: Tertiary Parallelism (Upper Voices) - SUSTAINED VERSION
Detects instances where a third (3 or 4 semitones) is maintained for 3+
consecutive notes between the FIRST and SECOND voices (top and middle), with a
minimum note duration of 1/8. Same logic as the octal/quintal patterns,
including the flattening of consecutive identical pairs.
"""
from typing import Dict, List, Tuple
from base_analyzer import BaseAnalyzer
from sequence_utils import finalize_run


class TertiaryParallelismAnalyzer(BaseAnalyzer):
    """
    Analyzes sustained tertiary (3rd) parallelism between the upper voices
    (1st and 2nd) of the composition.

    Requirements:
    - Must have 3+ consecutive notes maintaining a third (3 or 4 semitones)
    - Each note must be at least 1/8 note duration (0.5 beats in 4/4 time)
    - Analyzes the first and second voices (top and middle)

    Minor third = 3 semitones, major third = 4 semitones
    """

    def __init__(self, min_consecutive: int = 3, min_duration: float = 0.5,
                 collapse_repeats: bool = True):
        super().__init__()
        self.pattern_name = 'tertiary_parallelism'
        self.min_consecutive = min_consecutive
        self.min_duration = min_duration
        # True: consecutive identical pairs inside a run collapse to one step
        # before the >= min_consecutive rule. False: legacy behaviour.
        self.collapse_repeats = collapse_repeats

    def analyze_file(self, xml_path: str) -> Dict:
        parsed = self.parse_xml_file(xml_path)
        if 'error' in parsed:
            return parsed

        parts = parsed['parts']
        part_ids = list(parts.keys())

        # Need first AND second voices.
        if len(part_ids) < 2:
            return {
                'error': 'Need at least 2 voices for upper-voice parallelism analysis',
                'file_name': parsed['file_name'],
                'pattern_name': self.pattern_name
            }

        # Upper voices: 1st (top) and 2nd (middle).
        voice1 = parts[part_ids[0]]
        voice2 = parts[part_ids[1]]
        
        voice1_filtered = [n for n in voice1 if n['duration'] >= self.min_duration]
        voice2_filtered = [n for n in voice2 if n['duration'] >= self.min_duration]

        sequences = self._find_sustained_sequences(
            voice1_filtered,
            voice2_filtered,
            interval_semitones=(3, 4),   # minor or major third
            min_consecutive=self.min_consecutive
        )

        num_sequences = len(sequences)

        # Count unique voice1 indices to avoid double counting
        # (seq['notes'] holds the FLATTENED steps when collapse_repeats=True)
        unique_voice1_indices = set()
        for seq in sequences:
            for note in seq['notes']:
                unique_voice1_indices.add(note['voice1_idx'])
        total_notes_in_sequences = len(unique_voice1_indices)
        longest_sequence = max([seq['length'] for seq in sequences], default=0)

        total_valid_notes = len(voice1_filtered)
        sequence_percent = (total_notes_in_sequences / total_valid_notes * 100) \
                           if total_valid_notes > 0 else 0

        # Normalize to 0-1 range for ML
        sequence_normalized = sequence_percent / 100
        # Safety clamp
        sequence_normalized = max(0.0, min(1.0, sequence_normalized))

        return {
            'pattern_name': self.pattern_name,
            'file_name': parsed['file_name'],
            'sustained_sequences': num_sequences,
            'raw_pairs_in_sequences': sum(seq['raw_length'] for seq in sequences),
            'total_notes_in_sequences': total_notes_in_sequences,
            'longest_sequence': longest_sequence,
            'total_valid_notes': total_valid_notes,
            'sequence_percent': sequence_percent,
            'min_consecutive': self.min_consecutive,
            'min_duration': self.min_duration,
            'collapse_repeats': self.collapse_repeats,
            'feature_value': sequence_normalized,
            'sequences_detail': sequences
        }

    def _find_sustained_sequences(
        self,
        voice1: List[Dict],
        voice2: List[Dict],
        interval_semitones: Tuple[int, ...],
        min_consecutive: int
    ) -> List[Dict]:
        if len(voice1) == 0 or len(voice2) == 0:
            return []

        sequences = []
        current_sequence = []

        v2_by_start = {}
        for idx, note in enumerate(voice2):
            start_key = round(note['start_time'], 4)
            v2_by_start.setdefault(start_key, []).append((idx, note))

        for idx1, note1 in enumerate(voice1):
            start_key = round(note1['start_time'], 4)

            if start_key in v2_by_start:
                for idx2, note2 in v2_by_start[start_key]:
                    interval = abs(note1['midi'] - note2['midi'])

                    if interval in interval_semitones:
                        current_sequence.append({
                            'voice1_idx': idx1,
                            'voice2_idx': idx2,
                            'measure': note1['measure'],
                            'interval': interval,
                            'voice1_midi': note1['midi'],
                            'voice2_midi': note2['midi'],
                            'voice1_pitch': note1['pitch_name'],
                            'voice2_pitch': note2['pitch_name']
                        })
                    else:
                        run = finalize_run(current_sequence, self._pair_key, min_consecutive,
                                            self.collapse_repeats)
                        if run:
                            sequences.append(self._make_sequence(run))
                        current_sequence = []
            else:
                run = finalize_run(current_sequence, self._pair_key, min_consecutive,
                                    self.collapse_repeats)
                if run:
                    sequences.append(self._make_sequence(run))
                current_sequence = []

        run = finalize_run(current_sequence, self._pair_key, min_consecutive,
                            self.collapse_repeats)
        if run:
            sequences.append(self._make_sequence(run))

        return sequences

    @staticmethod
    def _pair_key(entry: Dict):
        """Identity of a step: the full pair of MIDI pitches (both voices)."""
        return (entry['voice1_midi'], entry['voice2_midi'])

    @staticmethod
    def _make_sequence(run: Dict) -> Dict:
        steps = run['steps']
        return {
            'start_measure': steps[0]['measure'],
            'end_measure':   steps[-1]['measure'],
            'length':        run['length'],       # flattened length
            'raw_length':    run['raw_length'],   # before collapsing
            'notes':         steps.copy()
        }
