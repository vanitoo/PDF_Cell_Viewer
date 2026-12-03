import io
import unittest
from terminal_progress import Progress, duration


class ProgressTests(unittest.TestCase):
    def test_resume_and_eta(self):
        now=[0.0]
        stream=io.StringIO()
        p=Progress("TRAIN",4000,40,stream=stream,clock=lambda:now[0])
        self.assertIn("40/4000",p.render())
        self.assertIn("ETA --:--",p.render())
        now[0]=2
        p.advance("iter 2/100 1.pdf:1")
        self.assertIn("41/4000",stream.getvalue())
        self.assertIn("0.50/s",stream.getvalue())
        self.assertIn("1.pdf:1",stream.getvalue())

    def test_zero_and_completion(self):
        p=Progress("VALIDATE",0,stream=io.StringIO())
        self.assertIn("100.0%",p.render())
        p=Progress("DETAIL",1,stream=io.StringIO())
        p.advance()
        self.assertIn("100.0%",p.render())
        self.assertEqual(duration(3661),"01:01:01")

    def test_narrow_terminal_keeps_file_and_page(self):
        p=Progress("TRAIN",4000,908,stream=io.StringIO())
        line=p.render("iter 23/100 PDF 4/8 p41 (29/40) very-long-file-name.pdf",limit=100)
        self.assertIn("908/4000",line)
        self.assertIn("PDF 4/8 p41",line)
        self.assertIn("ETA",line)
        self.assertLessEqual(len(line),100)
