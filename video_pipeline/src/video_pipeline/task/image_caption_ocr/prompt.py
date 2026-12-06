"""Prompt and structured output model for combined Image Caption + OCR task."""

from pydantic import BaseModel, Field


class ImageCaptionOCR(BaseModel):
    """Structured output for image caption and OCR extraction."""

    caption: str = Field(
        ...,
        description="A factual paragraph (50-120 words) describing the screenshot as a computer "
        "screen: the application or website, the view on screen, its main regions, the current "
        "state (open menus and dialogs, selected or focused element, entered values, cursor "
        "position) and what the user appears to be doing.",
        json_schema_extra={"maxLength": 1200},
    )
    ocr_texts: list[str] = Field(
        default_factory=list,
        description="The readable UI text in reading order (top-to-bottom, left-to-right): "
        "window and tab titles, menu and toolbar labels, button and field labels, field "
        "values, dialog text and document content. One item per UI element or text line, each "
        "item listed once. Empty list if no text is readable.",
        # Bounds a repetition loop so the answer still ends as valid JSON (deduplicated later).
        json_schema_extra={"maxItems": 48, "items": {"type": "string", "maxLength": 120}},
    )


CAPTION_OCR_PROMPT = """This image is one frame of a screen recording of someone using a computer.

1. caption: one paragraph (50-120 words) describing the screen, in factual language.
   - Name the operating system, application or website, and the document, page or view open.
   - Describe the layout: toolbars, ribbons, sidebars, panels, main canvas or content area.
   - Describe the current state: open menus, dialogs or pop-ups; the selected or highlighted
     item; the focused field and its value; checked boxes and active tabs; where the mouse
     cursor is and what it points at.
   - Say what the user appears to be doing at this moment, from what is visible on screen.
   - Do not describe colours, lighting or style unless they identify a UI element.

2. ocr_texts: the readable on-screen text, transcribed exactly.
   - Order: top-to-bottom, left-to-right; window title and tabs first.
   - One item per UI element or text line: menu items, button labels, field labels and their
     values, dialog text, status bar, and document content such as cells, code or slide text.
   - List each item once. Skip text too small or blurry to read; do not guess.
   - Return an empty list if no text is readable.
"""
