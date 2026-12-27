"""What the voice worker's own check takes for a wrong take (models/voxcpm2/nodes/osg_voxcpm2/check.py)."""
import importlib.util
import os
import unittest

PATH = os.path.join(os.path.dirname(__file__), "..", "models", "voxcpm2", "nodes", "osg_voxcpm2", "check.py")
spec = importlib.util.spec_from_file_location("voxcpm2_check", PATH)
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


class Tags(unittest.TestCase):
    def ok(self, text, heard):
        self.assertEqual(check.wrong(text, heard), 0, (text, heard))

    def bad(self, text, heard):
        self.assertGreater(check.wrong(text, heard), 0, (text, heard))

    def test_a_sound_is_not_a_missing_word(self):
        self.ok("[Surprise-wa] You painted the whole kitchen by yourself.", "You painted the whole kitchen by yourself.")
        self.ok("[Surprise-wa] You painted the whole kitchen by yourself.", "Wow, you painted the whole kitchen by yourself.")
        self.ok("[Dissatisfaction-hnn] The train is late again.", "Hmph. The train is late again.")
        self.ok("[Question-en] You are leaving already?", "Huh? You are leaving already?")

    def test_a_laugh_may_be_heard_at_either_end(self):
        self.ok("[laughing] That is the best thing I have heard all week.", "Ha ha ha! That is the best thing I have heard all week.")
        self.ok("That is the best thing I have heard. [laughing]", "That is the best thing I have heard. Ha ha.")
        self.ok("I told him the truth, [laughing] and he fell off his chair.", "I told him the truth, haha, and he fell off his chair.")

    def test_a_tag_read_out_loud_is_wrong(self):
        self.bad("[laughing] That is the best thing I have heard all week.", "Laughing. That is the best thing I have heard all week.")
        self.bad("[Question-ah] You are leaving already?", "Question ah. You are leaving already?")

    def test_words_that_were_not_asked_for_are_still_wrong(self):
        self.bad("[laughing] The kettle is on the stove.", "Anyway this mug was my favorite of all. The kettle is on the stove.")
        self.bad("The kettle is on the stove now.", "Anyway, this mug. The kettle is on the stove now.")
        self.bad("[sigh] It has been a very long day at the office.", "Mm.")
        self.ok("The kettle is on the stove now.", "The kettle is on the stove now.")

    def test_the_names_in_a_conversation_stay_words(self):
        self.ok("Please [Speaker_2] come in and sit down here.", "Please speaker two come in and sit down here.")


if __name__ == "__main__":
    unittest.main()
