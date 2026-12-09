"""실험 결론을 잘못 내릴 수 있는 누적·초기화·스냅샷 오류를 검사한다."""
import unittest
import torch
from deep_learning.data import prepare_data
from deep_learning.engine import train
from deep_learning.evaluate import evaluate
from deep_learning.model import initial_state, fresh_model


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.data = prepare_data()
        cls.state = initial_state()

    def test_split_and_repeatable_order(self):
        d = self.data
        other = prepare_data()
        self.assertEqual(d.train_x.shape, (1280, 64))
        self.assertEqual(d.test_x.shape, (517, 64))
        self.assertFalse(set(d.train_indices) & set(d.test_indices))
        self.assertTrue((d.train_indices == other.train_indices).all())
        self.assertGreaterEqual(float(d.train_x.min()), 0)
        self.assertLessEqual(float(d.train_x.max()), 1)

    def test_accumulation_matches_independent_full_batch_update(self):
        d = self.data
        reference = fresh_model(self.state)
        optimizer = torch.optim.SGD(reference.parameters(), lr=0.1, momentum=0)
        optimizer.zero_grad()
        torch.nn.functional.cross_entropy(reference(d.train_x[:32]), d.train_y[:32]).backward()
        optimizer.step()
        for micro, count in [(8, 4), (4, 8)]:
            actual = train(d.train_x[:32], d.train_y[:32], self.state, micro, count, epochs=1)
            self.assertEqual(actual.steps, 1)
            for a, b in zip(reference.parameters(), actual.model.parameters()):
                torch.testing.assert_close(a, b, rtol=0, atol=1e-6)
        # 학습 함수가 입력 초기 상태를 바꾸지 않는지도 확인한다.
        for key, value in initial_state().items():
            self.assertTrue(torch.equal(value, self.state[key]))

    def test_snapshot_and_step_timing(self):
        d = self.data
        full = train(d.train_x[:64], d.train_y[:64], self.state, 8, 1, epochs=2)
        first = train(d.train_x[:32], d.train_y[:32], self.state, 8, 1, epochs=1)
        self.assertEqual(full.steps, 16)
        self.assertTrue(torch.equal(full.first32, first.first32))
        self.assertNotEqual(full.first32.data_ptr(), full.model[0].weight.data_ptr())
        metrics = evaluate(full.model, d.test_x, d.test_y)
        self.assertEqual(metrics['total'], 517)
        self.assertEqual(metrics['accuracy'], metrics['correct'] / 517)


if __name__ == '__main__':
    unittest.main()
