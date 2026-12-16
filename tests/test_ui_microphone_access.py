from dataclasses import dataclass
from pathlib import Path

from ui_harness import Machine, echo_play, hides, page_env, sees, settle

from pyscribe.audio.permission import Access
from pyscribe.ui.control.permission import MicrophoneAccess

SETTINGS_PAGE = "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone"


@dataclass
class FakeMacMicrophones:
    answer: Access
    asked: int = 0
    app: str = "Terminal"
    settings_page: str = SETTINGS_PAGE

    def access(self) -> Access:
        return self.answer

    def ask(self) -> None:
        self.asked += 1


async def test_a_mac_that_never_asked_asks_once_when_the_window_opens(tmp_path: Path) -> None:
    microphones = FakeMacMicrophones(Access.NOT_ASKED)
    async for env in page_env(tmp_path, echo_play, machine=Machine(microphones=microphones)):
        assert env.user.client
        with env.user.client:
            await env.page.tick()
        assert microphones.asked == 1
        await hides(env.user, marker="microphone-denied")


async def test_a_mac_that_allowed_the_microphones_neither_asks_nor_warns(tmp_path: Path) -> None:
    microphones = FakeMacMicrophones(Access.GRANTED)
    async for env in page_env(tmp_path, echo_play, machine=Machine(microphones=microphones)):
        await hides(env.user, marker="microphone-denied")
        assert microphones.asked == 0


async def test_denied_microphones_name_the_app_to_allow_and_open_its_settings(
    tmp_path: Path,
) -> None:
    microphones = FakeMacMicrophones(Access.DENIED)
    async for env in page_env(tmp_path, echo_play, machine=Machine(microphones=microphones)):
        user = env.user
        await sees(user, marker="microphone-denied")
        await sees(user, "macOS does not let Terminal use the microphones")
        assert microphones.asked == 0

        user.find(marker="microphone-settings").click()
        await settle(env)
        assert env.dialogs.opened == [SETTINGS_PAGE]

        microphones.answer = Access.GRANTED
        assert user.client
        with user.client:
            await env.page.tick()
        await hides(user, marker="microphone-denied")


async def test_settings_that_cannot_be_opened_say_why(tmp_path: Path) -> None:
    microphones = FakeMacMicrophones(Access.DENIED)
    async for env in page_env(tmp_path, echo_play, machine=Machine(microphones=microphones)):
        env.dialogs.open_problem = "open: no such page"
        env.user.find(marker="microphone-settings").click()
        await settle(env)
        await sees(env.user, "open: no such page")


def test_the_question_is_asked_once_however_often_the_window_opens() -> None:
    microphones = FakeMacMicrophones(Access.NOT_ASKED)
    access = MicrophoneAccess(microphones)
    access.ask_if_never_asked()
    access.ask_if_never_asked()
    assert microphones.asked == 1
