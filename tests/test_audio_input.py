import unittest
from unittest.mock import Mock, patch

import numpy as np

from app import audio_input


class AudioInputTests(unittest.TestCase):
    def setUp(self):
        self.devices = [
            {"name": "Speakers", "max_input_channels": 0, "hostapi": 0,
             "default_samplerate": 48000},
            {"name": "USB Mic", "max_input_channels": 1, "hostapi": 0,
             "default_samplerate": 44100},
            {"name": "Kernel Mic", "max_input_channels": 2, "hostapi": 1,
             "default_samplerate": 48000},
            {"name": "Laptop Mic", "max_input_channels": 1, "hostapi": 0,
             "default_samplerate": 16000},
        ]
        self.host_apis = [{"name": "Windows WASAPI"}, {"name": "Windows WDM-KS"}]

    def test_filters_outputs_and_wdm_ks_and_prefers_default(self):
        found = audio_input.compatible_input_devices(
            self.devices, self.host_apis, default_device=3
        )
        self.assertEqual([index for index, _ in found], [3, 1])

    def test_prefer_native_wasapi_representation_and_exclude_loopback(self):
        devices = [
            {"name":"Conexant Mic","max_input_channels":2,"hostapi":0,"default_samplerate":48000},
            {"name":"Conexant Mic","max_input_channels":2,"hostapi":1,"default_samplerate":48000},
            {"name":"Stereo Mix","max_input_channels":2,"hostapi":1,"default_samplerate":48000},
        ]
        apis = [{"name":"MME"},{"name":"Windows WASAPI"}]
        self.assertEqual([i for i,d in audio_input.preferred_input_devices(devices,apis,0)], [1,0])
        self.assertEqual(audio_input.preferred_capture_formats(devices[1],apis)[0],(48000,2))

    def test_capture_formats_prefer_vosk_native_rate_when_supported(self):
        formats = audio_input._capture_formats(self.devices[1])

        self.assertEqual(formats[0], (audio_input.VOSK_RATE, 1))
        self.assertIn((44100, 1), formats)

    @patch("app.audio_input.sd.wait")
    @patch("app.audio_input.sd.rec")
    @patch("app.audio_input.sd.check_input_settings")
    @patch("app.audio_input._devices_and_host_apis")
    @patch("app.audio_input.sd.default")
    def test_default_failure_falls_back_to_next_input(
        self, default, inventory, check, rec, wait
    ):
        default.device = [1, 0]
        inventory.return_value = (self.devices, self.host_apis)

        def check_settings(device, samplerate, channels, dtype):
            if device == 1:
                raise RuntimeError("device busy")

        check.side_effect = check_settings
        rec.return_value = np.zeros((160, 1), dtype=np.int16)
        result = audio_input.record_vosk_audio(seconds=0.01)

        self.assertEqual(result.dtype, np.int16)
        self.assertEqual(len(result), 160)
        self.assertGreaterEqual(check.call_count, 2)
        rec.assert_called_once()
        self.assertEqual(rec.call_args.kwargs["device"], 3)

    @patch("app.audio_input._devices_and_host_apis")
    @patch("app.audio_input.sd.default")
    def test_no_input_devices_fails_clearly(self, default, inventory):
        default.device = [0, 0]
        inventory.return_value = ([self.devices[0]], self.host_apis)
        with self.assertRaisesRegex(RuntimeError, "No compatible microphone"):
            audio_input.record_vosk_audio()



class AdaptiveCaptureTests(unittest.TestCase):
    def collect(self, levels, **kwargs):
        frames = iter(np.full(1600, level, dtype=np.int16) for level in levels)
        return audio_input.capture_utterance(lambda: next(frames), **kwargs)

    @patch("app.audio_input.speech_detector", return_value=lambda audio: audio_input.voice_activity_level(audio)>500)
    @patch("app.audio_input.sd.RawInputStream")
    @patch("app.audio_input.sd.check_input_settings")
    @patch("app.audio_input._devices_and_host_apis")
    @patch("app.audio_input.sd.default")
    def test_stream_closes_after_capture(self, default, inventory, check, stream_factory, _detector):
        default.device = [0, 0]
        inventory.return_value = ([{"name":"Mic", "max_input_channels":1,
                                    "hostapi":0, "default_samplerate":16000}],
                                  [{"name":"WASAPI"}])
        stream = stream_factory.return_value
        stream.read.side_effect = [
            (memoryview(np.full(1600, level, dtype=np.int16)), False)
            for level in [100]*6 + [900]*5 + [100]*45
        ]
        ready = Mock()
        result = audio_input.record_voice_message(on_ready=ready)
        self.assertEqual(len(result), 50*1600)
        stream.start.assert_called_once()
        ready.assert_called_once()
        stream.close.assert_called_once()

    def test_vad_silence_is_rejected(self):
        detector = audio_input.speech_detector()
        self.assertFalse(detector(np.zeros(1600, dtype=np.int16)))

    def test_detector_rejects_loud_non_speech(self):
        result = self.collect([800]*50, detector=lambda frame: False, min_voice_frames=3)
        self.assertEqual(len(result), 0)

    def test_short_pause_does_not_end_minimum_recording(self):
        result = self.collect([800]*8 + [0]*15 + [800]*9 + [0]*18,
                              detector=lambda frame: np.any(frame),
                              min_record_seconds=5.0, silence_timeout=1.2)
        self.assertEqual(np.count_nonzero(result == 800),17*1600)

    def test_requires_more_than_one_speech_frame(self):
        result = self.collect([800] + [0]*15, detector=lambda frame: np.any(frame),
                              min_voice_frames=3)
        self.assertEqual(len(result), 0)

    def test_noise_reduction_improves_stationary_noise_snr(self):
        rng = np.random.default_rng(23)
        ambient = rng.normal(0, 400, 9600).astype(np.int16)
        t = np.arange(16000) / 16000
        clean = (1500 * np.sin(2*np.pi*420*t) +
                 700 * np.sin(2*np.pi*730*t)).astype(np.int16)
        noisy = (clean.astype(np.float64) + rng.normal(0, 400, len(t))).astype(np.int16)
        profile = audio_input.noise_profile(ambient)
        result = audio_input.suppress_steady_noise(noisy, profile)
        self.assertEqual(len(result), len(noisy))
        error_before = np.mean((noisy.astype(float)-clean)**2)
        error_after = np.mean((result.astype(float)-clean)**2)
        self.assertLess(error_after, error_before)
        quiet = audio_input.suppress_steady_noise(ambient, profile)
        self.assertLess(audio_input.voice_activity_level(quiet),
                        audio_input.voice_activity_level(ambient))

    def test_background_noise_can_end_utterance(self):
        result = self.collect([450]*4 + [1800]*8 + [450]*15,
                              threshold=1100, end_threshold=770)
        self.assertEqual(np.count_nonzero(result == 1800), 8*1600)
        self.assertLess(len(result), 3*16000)

    def test_no_speech_returns_empty(self):
        self.assertEqual(len(self.collect([0] * 50)), 0)

    def test_pause_and_long_speech_retained(self):
        levels = [0]*5 + [800]*35 + [0]*10 + [800]*40 + [0]*15
        result = self.collect(levels)
        self.assertGreater(len(result), 6*16000)
        self.assertEqual(np.count_nonzero(result), 75*1600)

    def test_max_duration(self):
        self.assertEqual(len(self.collect([800]*200)), 20*16000)

    def test_cancelled_returns_empty(self):
        self.assertEqual(len(self.collect([], cancelled=lambda: True)), 0)

    def test_complete_segments_retained(self):
        recognizer = Mock()
        recognizer.AcceptWaveform.side_effect = [True, False, True]
        recognizer.Result.side_effect = ['{"text":"first sentence"}','{"text":"second sentence"}']
        recognizer.FinalResult.return_value = '{"text":"last words"}'
        result = audio_input.transcribe_vosk(np.zeros(12000, dtype=np.int16), recognizer)
        self.assertEqual(result["text"], "first sentence second sentence last words")


if __name__ == "__main__":
    unittest.main()
