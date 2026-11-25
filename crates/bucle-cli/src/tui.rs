use std::{
    env, io,
    path::Path,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, Sender, TryRecvError},
    },
    thread,
    time::{Duration, Instant},
};

use anyhow::{Context, Result};
use ratatui::{
    DefaultTerminal, Frame,
    crossterm::{
        event::{
            self, DisableBracketedPaste, DisableMouseCapture, EnableBracketedPaste,
            EnableMouseCapture, Event, KeyCode, KeyEventKind, KeyModifiers,
            KeyboardEnhancementFlags, MouseButton, MouseEventKind, PopKeyboardEnhancementFlags,
            PushKeyboardEnhancementFlags,
        },
        execute,
    },
    layout::{Constraint, Layout, Position, Rect},
    style::{Color, Style, Stylize},
    text::{Line, Span},
    widgets::{Block, BorderType, Borders, Paragraph, Wrap},
};
use serde_json::Value;

use bucle_engine::cuda::RouteCounts;

use crate::session::{Channel, GenerationEvent, Options, Session};

const BACKGROUND: Color = Color::Rgb(10, 10, 10);
const PANEL: Color = Color::Rgb(20, 20, 20);
const SHADE: Color = Color::Rgb(30, 30, 30);
const TEXT: Color = Color::Rgb(238, 238, 238);
const DIM: Color = Color::Rgb(128, 128, 128);
const ACCENT: Color = Color::Rgb(185, 123, 238);
const MIN_WIDE: u16 = 78;
const CHAT_INSET: u16 = 3;
const SPINNER_TICK: Duration = Duration::from_millis(100);

pub(crate) struct DeviceInfo {
    /// "GPU 0  GTX 1080" or "CPU  16 threads".
    pub name: String,
    /// Expert pool and memory lines, in display order.
    pub details: Vec<String>,
    /// CUDA ordinal for a GPU; None for the CPU, which computes every other route.
    pub ordinal: Option<usize>,
}

pub(crate) struct SessionInfo {
    pub capacity: usize,
    pub pool: Vec<DeviceInfo>,
    pub draft: bool,
}

enum Update {
    Decoding {
        context: usize,
        input: usize,
        routes: RouteCounts,
    },
    Text(Channel, String, Duration),
    Progress(Progress),
    Done {
        phase: Phase,
        elapsed: Duration,
    },
    Rejected(String),
    Failed(anyhow::Error),
}

#[derive(Default)]
struct Progress {
    generated: usize,
    context: usize,
    routes: RouteCounts,
    elapsed: Duration,
    total_elapsed: Duration,
}

enum Phase {
    Prefill,
    Decode,
    Done,
    Stopped,
    Limit,
}

struct Turn {
    prompt: String,
    answer: String,
    phase: Phase,
    progress: Progress,
    first_text: Option<Duration>,
    input_tokens: usize,
    thinking: String,
    show_thinking: bool,
}

struct ChatView {
    info: SessionInfo,
    routes: RouteCounts,
    turns: Vec<Turn>,
    location: String,
    input: String,
    caret: usize,
    busy: bool,
    notice: Option<String>,
    // Distance from the bottom keeps the viewport pinned during streaming.
    scroll: u16,
    transcript: Rect,
    animation_start: Instant,
    thinking_headers: Vec<(Rect, usize)>,
}

pub(crate) fn chat(
    session: &mut Session<'_>,
    effort: &Value,
    options: &Options,
    info: SessionInfo,
) -> Result<()> {
    let (input, prompts) = mpsc::channel();
    let (updates, output) = mpsc::channel();
    let cancel = AtomicBool::new(false);
    thread::scope(|scope| {
        let worker = scope.spawn(|| generate(session, effort, options, prompts, updates, &cancel));
        let result = run_terminal(info, &input, &output, &cancel);
        cancel.store(true, Ordering::Relaxed);
        drop(input);
        worker
            .join()
            .map_err(|_| anyhow::anyhow!("chat worker panicked"))??;
        result
    })
}

fn generate(
    session: &mut Session<'_>,
    effort: &Value,
    options: &Options,
    prompts: Receiver<String>,
    updates: Sender<Update>,
    cancel: &AtomicBool,
) -> Result<()> {
    let mut close_previous = false;
    for prompt in prompts {
        let start = Instant::now();
        let prepared = match session.prepare_terminal_turn(&prompt, effort, close_previous, options)
        {
            Ok(prepared) => prepared,
            Err(error) => {
                if updates
                    .send(Update::Rejected(format!("{error:#}")))
                    .is_err()
                {
                    break;
                }
                continue;
            }
        };
        let mut decode_start = start;
        let completion = session.generate_observed(
            prepared,
            || cancel.load(Ordering::Relaxed),
            |event| {
                let update = match event {
                    GenerationEvent::Decoding {
                        context,
                        input,
                        routes,
                    } => {
                        decode_start = Instant::now();
                        Update::Decoding {
                            context,
                            input,
                            routes,
                        }
                    }
                    // Terminal chat declares no tools.
                    GenerationEvent::ToolCall(..) => return Ok(()),
                    GenerationEvent::Text(channel, text) => {
                        Update::Text(channel, text.to_owned(), start.elapsed())
                    }
                    GenerationEvent::Progress {
                        generated,
                        context,
                        routes,
                    } => Update::Progress(Progress {
                        generated,
                        context,
                        routes,
                        elapsed: decode_start.elapsed(),
                        total_elapsed: start.elapsed(),
                    }),
                };
                updates.send(update).context("chat closed")
            },
        );
        match completion {
            Ok(completion) => {
                close_previous = completion.length_limited;
                if updates
                    .send(Update::Done {
                        phase: if completion.interrupted {
                            Phase::Stopped
                        } else if completion.length_limited {
                            Phase::Limit
                        } else {
                            Phase::Done
                        },
                        elapsed: start.elapsed(),
                    })
                    .is_err()
                {
                    break;
                }
            }
            Err(error) => {
                return updates.send(Update::Failed(error)).context("chat closed");
            }
        }
    }
    Ok(())
}

fn run_terminal(
    info: SessionInfo,
    input: &Sender<String>,
    output: &Receiver<Update>,
    cancel: &AtomicBool,
) -> Result<()> {
    let mut view = ChatView::new(info);
    let mut terminal = ratatui::try_init().context("open chat terminal")?;
    let result = (|| {
        execute!(
            io::stdout(),
            EnableBracketedPaste,
            EnableMouseCapture,
            PushKeyboardEnhancementFlags(KeyboardEnhancementFlags::DISAMBIGUATE_ESCAPE_CODES)
        )?;
        view.run(&mut terminal, input, output, cancel)
    })();
    let modes = execute!(
        io::stdout(),
        PopKeyboardEnhancementFlags,
        DisableMouseCapture,
        DisableBracketedPaste
    );
    let restore = ratatui::try_restore();
    result?;
    modes?;
    restore?;
    Ok(())
}

impl ChatView {
    fn new(info: SessionInfo) -> Self {
        Self {
            info,
            routes: RouteCounts::default(),
            turns: Vec::new(),
            location: env::current_dir()
                .map_or_else(|_| String::new(), |path| working_location(&path)),
            input: String::new(),
            caret: 0,
            busy: false,
            notice: None,
            scroll: 0,
            transcript: Rect::default(),
            animation_start: Instant::now(),
            thinking_headers: Vec::new(),
        }
    }

    fn run(
        &mut self,
        terminal: &mut DefaultTerminal,
        input: &Sender<String>,
        output: &Receiver<Update>,
        cancel: &AtomicBool,
    ) -> Result<()> {
        let mut dirty = true;
        let mut last_draw = Instant::now();
        loop {
            loop {
                match output.try_recv() {
                    Ok(update) => {
                        self.update(update)?;
                        dirty = true;
                    }
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => anyhow::bail!("chat worker stopped"),
                }
            }
            if dirty || (self.busy && last_draw.elapsed() >= SPINNER_TICK) {
                terminal.draw(|frame| self.draw(frame))?;
                last_draw = Instant::now();
                dirty = false;
            }
            if !event::poll(Duration::from_millis(24))? {
                continue;
            }
            dirty = true;
            match event::read()? {
                Event::Key(key) if key.kind != KeyEventKind::Release => {
                    if key.modifiers.contains(KeyModifiers::CONTROL) {
                        match key.code {
                            KeyCode::Char('c') => return Ok(()),
                            KeyCode::Char('j') => self.insert("\n"),
                            KeyCode::Char('t') => {
                                if let Some(turn) = self
                                    .turns
                                    .iter_mut()
                                    .rev()
                                    .find(|turn| !turn.thinking.is_empty())
                                {
                                    turn.show_thinking = !turn.show_thinking;
                                }
                            }
                            _ => {}
                        }
                        continue;
                    }
                    match key.code {
                        KeyCode::Esc if self.busy => {
                            cancel.store(true, Ordering::Relaxed);
                            self.notice = Some("Stopping...".to_owned());
                        }
                        KeyCode::PageUp => self.scroll = self.scroll.saturating_add(8),
                        KeyCode::PageDown => self.scroll = self.scroll.saturating_sub(8),
                        KeyCode::Enter if key.modifiers.contains(KeyModifiers::SHIFT) => {
                            self.insert("\n")
                        }
                        KeyCode::Enter if !self.busy && !self.input.trim().is_empty() => {
                            cancel.store(false, Ordering::Relaxed);
                            let prompt = std::mem::take(&mut self.input);
                            input.send(prompt.clone()).context("chat worker stopped")?;
                            self.turns.push(Turn {
                                prompt,
                                answer: String::new(),
                                phase: Phase::Prefill,
                                progress: Progress::default(),
                                first_text: None,
                                input_tokens: 0,
                                thinking: String::new(),
                                show_thinking: false,
                            });
                            self.caret = 0;
                            self.busy = true;
                            self.animation_start = Instant::now();
                            self.notice = None;
                            self.scroll = 0;
                        }
                        KeyCode::Char(ch) if !ch.is_control() => {
                            self.input.insert(self.caret, ch);
                            self.caret += ch.len_utf8();
                        }
                        KeyCode::Left => self.caret = self.previous(),
                        KeyCode::Right => self.caret = self.next(),
                        KeyCode::Up => self.move_between_lines(false),
                        KeyCode::Down => self.move_between_lines(true),
                        KeyCode::Home => {
                            self.caret = self
                                .input
                                .get(..self.caret)
                                .and_then(|before| before.rfind('\n'))
                                .map_or(0, |index| index + 1)
                        }
                        KeyCode::End => {
                            self.caret = self
                                .input
                                .get(self.caret..)
                                .and_then(|after| after.find('\n'))
                                .map_or(self.input.len(), |index| self.caret + index)
                        }
                        KeyCode::Backspace => {
                            let previous = self.previous();
                            self.input.replace_range(previous..self.caret, "");
                            self.caret = previous;
                        }
                        KeyCode::Delete => self.input.replace_range(self.caret..self.next(), ""),
                        _ => {}
                    }
                }
                Event::Paste(paste) => {
                    let text = display_text(&paste.replace("\r\n", "\n"));
                    self.insert(&text);
                }
                Event::Mouse(mouse)
                    if self
                        .transcript
                        .contains(Position::new(mouse.column, mouse.row)) =>
                {
                    match mouse.kind {
                        MouseEventKind::ScrollUp => self.scroll = self.scroll.saturating_add(3),
                        MouseEventKind::ScrollDown => self.scroll = self.scroll.saturating_sub(3),
                        MouseEventKind::Up(MouseButton::Left) => {
                            self.toggle_thinking(Position::new(mouse.column, mouse.row));
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        }
    }

    fn toggle_thinking(&mut self, position: Position) {
        if let Some((_, index)) = self
            .thinking_headers
            .iter()
            .find(|(area, _)| area.contains(position))
            && let Some(turn) = self.turns.get_mut(*index)
        {
            turn.show_thinking = !turn.show_thinking;
        }
    }

    fn insert(&mut self, text: &str) {
        self.input.insert_str(self.caret, text);
        self.caret += text.len();
    }

    fn move_between_lines(&mut self, down: bool) {
        let Some((before, after)) = self.input.split_at_checked(self.caret) else {
            return;
        };
        let start = before.rfind('\n').map_or(0, |index| index + 1);
        let column = before.get(start..).map_or(0, |line| line.chars().count());
        let target = if down {
            let Some(end) = after.find('\n') else { return };
            self.caret + end + 1
        } else {
            let Some(end) = start.checked_sub(1) else {
                return;
            };
            self.input
                .get(..end)
                .and_then(|text| text.rfind('\n'))
                .map_or(0, |index| index + 1)
        };
        if let Some(line) = self
            .input
            .get(target..)
            .and_then(|text| text.split('\n').next())
        {
            self.caret = target
                + line
                    .char_indices()
                    .nth(column)
                    .map_or(line.len(), |(index, _)| index);
        }
    }

    fn previous(&self) -> usize {
        self.input
            .get(..self.caret)
            .and_then(|prefix| prefix.char_indices().next_back())
            .map_or(0, |(index, _)| index)
    }

    fn next(&self) -> usize {
        self.input
            .get(self.caret..)
            .and_then(|suffix| suffix.chars().next())
            .map_or(self.input.len(), |ch| self.caret + ch.len_utf8())
    }

    fn update(&mut self, update: Update) -> Result<()> {
        if let Update::Failed(error) = update {
            return Err(error);
        }
        let Some(turn) = self.turns.last_mut() else {
            return Ok(());
        };
        match update {
            Update::Decoding {
                context,
                input,
                routes,
            } => {
                turn.phase = Phase::Decode;
                turn.progress.context = context;
                turn.input_tokens = input;
                self.routes = routes;
            }
            Update::Text(Channel::Answer, text, elapsed) => {
                turn.first_text.get_or_insert(elapsed);
                turn.answer.push_str(&display_text(&text));
            }
            Update::Text(Channel::Reasoning, text, _) => {
                turn.thinking.push_str(&display_text(&text));
            }
            Update::Progress(mut progress) => {
                self.routes = std::mem::take(&mut progress.routes);
                turn.progress = progress;
            }
            Update::Done { phase, elapsed } => {
                turn.progress.total_elapsed = elapsed;
                turn.phase = phase;
                self.busy = false;
                self.notice = None;
            }
            Update::Rejected(reason) => {
                if let Some(rejected) = self.turns.pop()
                    && self.input.is_empty()
                {
                    self.input = rejected.prompt;
                    self.caret = self.input.len();
                }
                self.busy = false;
                self.notice = Some(display_text(&reason).replace('\n', " "));
            }
            Update::Failed(_) => {}
        }
        Ok(())
    }

    fn draw(&mut self, frame: &mut Frame<'_>) {
        let area = frame.area();
        frame.render_widget(Block::default().bg(BACKGROUND).fg(TEXT), area);
        let inset = u16::from(area.width >= 40) * 2;
        let mut chat = Rect::new(area.x + inset, area.y, area.width - inset, area.height);
        if area.width >= MIN_WIDE {
            let side_width = (area.width / 4 + 2).clamp(26, 44);
            let [left, _, right] = Layout::horizontal([
                Constraint::Min(0),
                Constraint::Length(2),
                Constraint::Length(side_width),
            ])
            .areas(chat);
            self.draw_stats(frame, right);
            chat = left;
        } else {
            chat.width -= inset;
        }
        let roomy = chat.height >= 12;
        let draft = Composer::new(
            &self.input,
            self.caret,
            chat.width.saturating_sub(CHAT_INSET * 2),
        );
        let editor_height = if roomy {
            (chat.height / 3)
                .clamp(1, 8)
                .min(u16::try_from(draft.lines.len()).unwrap_or(u16::MAX))
        } else {
            1
        };
        let [_, body, notice, composer, _, footer, _] = Layout::vertical([
            Constraint::Length(u16::from(roomy)),
            Constraint::Min(0),
            Constraint::Length(u16::from(self.notice.is_some())),
            Constraint::Length(editor_height + if roomy { 4 } else { 0 }),
            Constraint::Length(u16::from(roomy)),
            Constraint::Length(1),
            Constraint::Length(u16::from(roomy)),
        ])
        .areas(chat);
        self.transcript = body;
        // The draft borrows input, not the transcript or its scroll position.
        let glyphs = [
            "\u{280b}", "\u{2819}", "\u{2839}", "\u{2838}", "\u{283c}", "\u{2834}", "\u{2826}",
            "\u{2827}", "\u{2807}", "\u{280f}",
        ];
        let tick = self.animation_start.elapsed().as_millis() / SPINNER_TICK.as_millis();
        let spinner = glyphs
            .get((tick % glyphs.len() as u128) as usize)
            .copied()
            .unwrap_or("*");
        self.thinking_headers =
            Self::draw_transcript(&self.turns, &mut self.scroll, spinner, frame, body);
        if let Some(message) = &self.notice {
            frame.render_widget(Paragraph::new(message.as_str()).style(ACCENT), notice);
        }
        draft.draw(frame, composer, editor_height);
        let controls = "Ctrl+C quit";
        let [activity, keys] = Layout::horizontal([
            Constraint::Min(0),
            Constraint::Length(controls.len() as u16),
        ])
        .areas(footer);
        if self.busy {
            frame.render_widget(
                Paragraph::new(Line::from(vec![
                    Span::styled(spinner, ACCENT),
                    Span::styled("  Esc interrupt", DIM),
                ])),
                activity,
            );
        }
        frame.render_widget(Paragraph::new(controls).style(DIM).right_aligned(), keys);
    }

    fn draw_transcript(
        turns: &[Turn],
        scroll: &mut u16,
        spinner: &str,
        frame: &mut Frame<'_>,
        area: Rect,
    ) -> Vec<(Rect, usize)> {
        let mut thinking_headers = Vec::new();
        let inset = CHAT_INSET.min(area.width.saturating_sub(1));
        let text_width = area.width.saturating_sub(inset * 2);
        if text_width == 0 || area.height == 0 {
            return thinking_headers;
        }
        let mut sections = Vec::new();
        for (index, turn) in turns.iter().enumerate() {
            let prompt = Paragraph::new(turn.prompt.as_str()).wrap(Wrap { trim: false });
            sections.push((prompt, true, None));
            let mut lines = vec![Line::default()];
            if !turn.thinking.is_empty() {
                sections.push((Paragraph::new(lines), false, None));
                let active = matches!(turn.phase, Phase::Decode) && turn.first_text.is_none();
                let label = if active { "Thinking..." } else { "Thinking" };
                let header = Line::from(vec![
                    Span::styled(if active { spinner } else { ">" }, ACCENT),
                    Span::styled(format!(" {label}"), ACCENT),
                    Span::styled(
                        if turn.show_thinking {
                            "  hide"
                        } else {
                            "  show"
                        },
                        DIM,
                    ),
                ]);
                let width = u16::try_from(header.width()).unwrap_or(u16::MAX);
                sections.push((Paragraph::new(header), false, Some((index, width))));
                lines = Vec::new();
                if turn.show_thinking {
                    lines.extend(
                        turn.thinking
                            .trim_end_matches('\n')
                            .split('\n')
                            .map(|text| Line::styled(text, DIM)),
                    );
                }
                lines.push(Line::default());
            }
            if !turn.answer.is_empty() {
                lines.extend(
                    turn.answer
                        .trim_end_matches('\n')
                        .split('\n')
                        .map(Line::raw),
                );
                lines.push(Line::default());
            }
            if !matches!(turn.phase, Phase::Prefill) {
                lines.push(Line::styled(turn.stats(), DIM));
            }
            if matches!(turn.phase, Phase::Limit) {
                lines.push(Line::default());
                let notice = if turn.answer.trim().is_empty() {
                    "Token limit reached before an answer"
                } else {
                    "Token limit reached"
                };
                lines.push(Line::styled(notice, ACCENT));
            }
            let activity = match turn.phase {
                Phase::Prefill => Some("  Prefilling"),
                Phase::Decode => Some("  Working"),
                _ => None,
            };
            if let Some(activity) = activity {
                if matches!(turn.phase, Phase::Decode) {
                    lines.push(Line::default());
                }
                lines.push(Line::from(vec![
                    Span::styled(spinner, ACCENT),
                    Span::styled(activity, DIM),
                ]));
            }
            lines.push(Line::default());
            sections.push((
                Paragraph::new(lines).wrap(Wrap { trim: false }),
                false,
                None,
            ));
        }
        let sections: Vec<_> = sections
            .into_iter()
            .map(|(paragraph, prompt, toggle)| {
                let rows = paragraph.line_count(text_width);
                (paragraph, prompt, rows, toggle)
            })
            .collect();
        let total: usize = sections
            .iter()
            .map(|(_, prompt, rows, _)| rows + usize::from(*prompt) * 2)
            .sum();
        let tail = total.saturating_sub(usize::from(area.height));
        *scroll = (*scroll).min(u16::try_from(tail).unwrap_or(u16::MAX));
        let start = tail - usize::from(*scroll);
        let end = start + usize::from(area.height);
        let mut row = 0;
        for (paragraph, prompt, rows, toggle) in sections {
            let pad = usize::from(prompt);
            let next = row + rows + pad * 2;
            if prompt && row < end && next > start {
                let top = row.max(start);
                frame.render_widget(
                    input_surface(PANEL),
                    Rect::new(
                        area.x,
                        area.y + (top - start) as u16,
                        area.width,
                        (next.min(end) - top) as u16,
                    ),
                );
            }
            let text_start = row + pad;
            let top = text_start.max(start);
            let bottom = (text_start + rows).min(end);
            if top < bottom {
                let visible = Rect::new(
                    area.x + inset,
                    area.y + (top - start) as u16,
                    text_width,
                    (bottom - top) as u16,
                );
                if let Some((index, width)) = toggle {
                    thinking_headers.push((
                        Rect::new(visible.x, visible.y, visible.width.min(width), 1),
                        index,
                    ));
                }
                frame.render_widget(paragraph.scroll(((top - text_start) as u16, 0)), visible);
            }
            row = next;
            if row >= end {
                break;
            }
        }
        thinking_headers
    }

    fn draw_stats(&self, frame: &mut Frame<'_>, area: Rect) {
        frame.render_widget(Block::default().bg(PANEL), area);
        let last = self.turns.last();
        let input: usize = self.turns.iter().map(|turn| turn.input_tokens).sum();
        let output: usize = self.turns.iter().map(|turn| turn.progress.generated).sum();
        let filled = last.map_or(0, |turn| {
            if matches!(turn.phase, Phase::Prefill) {
                self.turns
                    .iter()
                    .rev()
                    .nth(1)
                    .map_or(0, |turn| turn.progress.context)
            } else {
                turn.progress.context
            }
        });
        let heading = |text| Line::raw(text).bold();
        let value = |text: String| Line::styled(text, DIM);
        let used = 100.0 * filled as f64 / self.info.capacity as f64;
        let mut lines = vec![
            heading("Session"),
            value(format!("{} turns", self.turns.len())),
            value(format!("{input} input tokens")),
            value(format!("{output} output tokens")),
            Line::default(),
            heading("Context"),
            value(format!("{filled} / {} tokens", self.info.capacity)),
            value(format!("{used:.0}% used")),
            Line::default(),
            heading("Pool"),
        ];
        for device in &self.info.pool {
            lines.push(Line::raw(device.name.as_str()).bold());
            lines.extend(device.details.iter().map(|detail| value(detail.clone())));
            let routes = match device.ordinal {
                Some(ordinal) => self.routes.gpu.get(ordinal).copied().unwrap_or(0),
                None => self.routes.cpu(),
            };
            lines.push(value(self.route_share(routes)));
        }
        lines.push(value(
            if self.info.draft {
                "DSpark on"
            } else {
                "DSpark off"
            }
            .to_owned(),
        ));
        let content = Rect::new(
            area.x + 2,
            area.y + 2,
            area.width.saturating_sub(4),
            area.height.saturating_sub(4),
        );
        frame.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }), content);
        if area.height >= 5 {
            let footer = Rect::new(content.x, area.bottom() - 2, content.width, 1);
            frame.render_widget(Paragraph::new(self.location.as_str()).style(DIM), footer);
        }
    }

    /// Cumulative over the session, so the split settles as routes accumulate.
    fn route_share(&self, routes: usize) -> String {
        if self.routes.total == 0 {
            "- of routes".to_owned()
        } else {
            format!(
                "{:.0}% of routes",
                100.0 * routes as f64 / self.routes.total as f64
            )
        }
    }
}

struct Composer<'a> {
    lines: Vec<&'a str>,
    caret_row: usize,
    caret_column: usize,
}

impl<'a> Composer<'a> {
    fn new(text: &'a str, caret: usize, width: u16) -> Self {
        let width = usize::from(width.max(1));
        let mut lines = Vec::new();
        let mut cursor = None;
        let mut start = 0;
        let mut column = 0;
        for (index, ch) in text.char_indices() {
            let mut utf8 = [0; 4];
            let symbol: &str = ch.encode_utf8(&mut utf8);
            let cells = Line::raw(symbol).width();
            if ch != '\n' && column > 0 && column + cells > width {
                if let Some(line) = text.get(start..index) {
                    lines.push(line);
                }
                start = index;
                column = 0;
            }
            if index == caret {
                cursor = Some((lines.len(), column.min(width - 1)));
            }
            if ch == '\n' {
                if let Some(line) = text.get(start..index) {
                    lines.push(line);
                }
                start = index + 1;
                column = 0;
            } else {
                column += cells;
            }
        }
        if let Some(line) = text.get(start..) {
            lines.push(line);
        }
        let (caret_row, caret_column) = if let Some(cursor) = cursor {
            cursor
        } else if column >= width {
            let cursor = (lines.len(), 0);
            lines.push("");
            cursor
        } else {
            (lines.len().saturating_sub(1), column)
        };
        Self {
            lines,
            caret_row,
            caret_column,
        }
    }

    fn draw(self, frame: &mut Frame<'_>, area: Rect, editor_height: u16) {
        if area.width <= CHAT_INSET * 2 || area.height == 0 {
            return;
        }
        frame.render_widget(input_surface(SHADE), area);
        let input = Rect::new(
            area.x + CHAT_INSET,
            area.y + u16::from(area.height > 1),
            area.width - CHAT_INSET * 2,
            editor_height.min(area.height),
        );
        if area.height > editor_height {
            let meta = Rect::new(input.x, area.bottom() - 2, input.width, 1);
            frame.render_widget(
                Paragraph::new(Line::from(vec![
                    Span::styled("Chat", ACCENT),
                    Span::styled(" / ", DIM),
                    Span::raw("Inkling 2 Mini"),
                    Span::styled(" / CUDA", DIM),
                ])),
                meta,
            );
        }
        let start = (self.caret_row + 1).saturating_sub(usize::from(input.height));
        let lines: Vec<_> = self
            .lines
            .into_iter()
            .skip(start)
            .take(usize::from(input.height))
            .map(Line::raw)
            .collect();
        frame.render_widget(Paragraph::new(lines), input);
        frame.set_cursor_position(Position::new(
            input.x + self.caret_column as u16,
            input.y + (self.caret_row - start) as u16,
        ));
    }
}

fn working_location(path: &Path) -> String {
    let directory = env::var_os("HOME")
        .as_deref()
        .and_then(|home| path.strip_prefix(Path::new(home)).ok())
        .map_or_else(
            || path.display().to_string(),
            |relative| {
                if relative.as_os_str().is_empty() {
                    "~".to_owned()
                } else {
                    format!("~/{}", relative.display())
                }
            },
        );
    display_text(&directory).replace('\n', " ")
}

fn input_surface(background: Color) -> Block<'static> {
    Block::default()
        .bg(background)
        .borders(Borders::LEFT)
        .border_type(BorderType::Thick)
        .border_style(Style::default().fg(ACCENT))
}

impl Turn {
    fn stats(&self) -> String {
        let state = match self.phase {
            Phase::Prefill | Phase::Decode | Phase::Limit => "",
            Phase::Stopped => " | stopped",
            Phase::Done => "",
        };
        let count = self.progress.generated;
        let seconds = self.progress.elapsed.as_secs_f64();
        let speed = if seconds > 0.0 {
            count as f64 / seconds
        } else {
            0.0
        };
        let first = self.first_text.map_or_else(
            || {
                if matches!(self.phase, Phase::Decode) {
                    "pending"
                } else {
                    "n/a"
                }
                .to_owned()
            },
            |elapsed| format!("{:.1}s", elapsed.as_secs_f64()),
        );
        let unit = if count == 1 { "token" } else { "tokens" };
        let total = self.progress.total_elapsed.as_secs_f64();
        format!("{speed:.1} tok/s | {count} {unit} | first text {first} | {total:.1}s total{state}")
    }
}

fn display_text(text: &str) -> String {
    text.chars()
        .filter_map(|ch| match ch {
            '\t' => Some(' '),
            '\n' => Some('\n'),
            ch if ch.is_control() => None,
            ch => Some(ch),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use ratatui::{Terminal, backend::TestBackend};

    use super::*;

    fn device(name: &str, details: &[&str], ordinal: Option<usize>) -> DeviceInfo {
        DeviceInfo {
            name: name.to_owned(),
            details: details.iter().map(|line| (*line).to_owned()).collect(),
            ordinal,
        }
    }

    fn session_info(capacity: usize) -> SessionInfo {
        SessionInfo {
            capacity,
            pool: vec![
                device(
                    "GPU 0  GTX 1080",
                    &["624 experts, 3.0 GiB", "dense, KV", "7.1 / 8.0 GiB VRAM"],
                    Some(0),
                ),
                device("CPU  16 threads", &["3072 experts mapped"], None),
            ],
            draft: false,
        }
    }

    fn contents_at(view: &mut ChatView, width: u16, height: u16) -> Result<String> {
        let mut terminal = Terminal::new(TestBackend::new(width, height))?;
        terminal.draw(|frame| view.draw(frame))?;
        Ok(terminal
            .backend()
            .buffer()
            .content()
            .chunks(usize::from(width))
            .map(|row| row.iter().map(|cell| cell.symbol()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n"))
    }

    fn contents(view: &mut ChatView, width: u16) -> Result<String> {
        contents_at(view, width, 26)
    }

    #[test]
    fn transcript_keeps_step_stats_separate_from_session_totals() -> Result<()> {
        let mut view = ChatView::new(session_info(2048));
        for (index, count) in [38, 32].into_iter().enumerate() {
            view.turns.push(Turn {
                prompt: format!("Question {}", index + 1),
                answer: "The model reuses its weights.".to_owned(),
                phase: Phase::Prefill,
                progress: Progress::default(),
                first_text: None,
                input_tokens: 0,
                thinking: String::new(),
                show_thinking: false,
            });
            view.update(Update::Decoding {
                context: 40 + index * 12,
                input: 40 - index * 28,
                routes: RouteCounts::default(),
            })?;
            view.update(Update::Text(
                Channel::Answer,
                String::new(),
                Duration::from_millis(1800),
            ))?;
            view.update(Update::Progress(Progress {
                generated: count,
                context: 100 + index * 55,
                routes: RouteCounts::default(),
                elapsed: Duration::from_secs(2),
                total_elapsed: Duration::from_secs(3),
            }))?;
            view.update(Update::Done {
                phase: Phase::Done,
                elapsed: Duration::from_millis(3200),
            })?;
        }
        let screen = contents(&mut view, 104)?;
        let mut lines = screen.lines();
        assert!(lines.next().is_some_and(|row| row.trim().is_empty()));
        assert!(
            screen
                .lines()
                .nth(2)
                .is_some_and(|row| row.contains("Question 1"))
        );
        let answer = screen
            .lines()
            .find(|row| row.contains("The model reuses"))
            .context("answer row")?;
        assert!(answer.starts_with("     The model"));
        assert!(!screen.contains("> Question") && !screen.contains("* The model"));
        assert!(screen.contains("52 input tokens") && screen.contains("70 output tokens"));
        assert!(screen.contains("155 / 2048"));
        assert!(screen.contains("19.0 tok/s | 38 tokens | first text 1.8s | 3.2s total"));
        assert!(screen.contains("16.0 tok/s | 32 tokens | first text 1.8s | 3.2s total"));
        assert!(!screen.contains("step 01") && !screen.contains("F2"));
        assert!(!contents(&mut view, 68)?.contains("Session"));
        Ok(())
    }

    #[test]
    fn pool_section_shows_each_devices_share_of_routes() -> Result<()> {
        let mut view = ChatView::new(SessionInfo {
            capacity: 2048,
            pool: vec![
                device(
                    "GPU 0  GTX 1080",
                    &["624 experts, 3.0 GiB", "dense, KV", "7.1 / 8.0 GiB VRAM"],
                    Some(0),
                ),
                device(
                    "GPU 1  GTX 1080",
                    &["512 experts, 2.5 GiB", "6.4 / 8.0 GiB VRAM"],
                    Some(1),
                ),
                device("CPU  16 threads", &["3072 experts mapped"], None),
            ],
            draft: false,
        });
        let empty = contents_at(&mut view, 104, 30)?;
        assert!(empty.contains("- of routes"));
        view.routes = RouteCounts {
            gpu: vec![620, 180],
            total: 1000,
            skipped: 0,
        };
        let screen = contents_at(&mut view, 104, 30)?;
        assert!(screen.contains("Pool") && !screen.contains("Runtime"));
        assert!(screen.contains("GPU 0  GTX 1080"));
        assert!(screen.contains("624 experts, 3.0 GiB"));
        assert!(screen.contains("dense, KV"));
        assert!(screen.contains("7.1 / 8.0 GiB VRAM"));
        assert!(screen.contains("62% of routes"));
        assert!(screen.contains("GPU 1  GTX 1080"));
        assert!(screen.contains("512 experts, 2.5 GiB"));
        assert!(screen.contains("6.4 / 8.0 GiB VRAM"));
        assert!(screen.contains("18% of routes"));
        assert!(screen.contains("CPU  16 threads"));
        assert!(screen.contains("3072 experts mapped"));
        assert!(screen.contains("20% of routes"));
        assert!(screen.contains("DSpark off"));
        Ok(())
    }

    #[test]
    fn composer_keeps_explicit_newlines_and_wraps_to_fit() {
        let draft = Composer::new("abcd\n\u{754c}ef\n", 8, 3);
        assert_eq!(draft.lines, ["abc", "d", "\u{754c}e", "f", ""]);
        assert_eq!((draft.caret_row, draft.caret_column), (2, 2));
        let end = Composer::new("abc", 3, 3);
        assert_eq!((end.caret_row, end.caret_column), (1, 0));
    }

    #[test]
    fn composer_grows_and_transcript_scrolls_without_moving_the_footer() -> Result<()> {
        let mut view = ChatView::new(session_info(2048));
        view.location = "~/Code/bucle".to_owned();
        for number in 0..10 {
            view.turns.push(Turn {
                prompt: format!("Prompt {number}"),
                answer: "Reply".to_owned(),
                phase: Phase::Done,
                progress: Progress::default(),
                first_text: None,
                input_tokens: 0,
                thinking: String::new(),
                show_thinking: false,
            });
        }
        let before = contents(&mut view, 104)?;
        let height = view.transcript.height;
        assert!(before.contains("Prompt 9") && !before.contains("Prompt 0"));
        view.insert("line one\nline two");
        let after = contents(&mut view, 104)?;
        assert_eq!(view.transcript.height, height - 1);
        assert!(after.contains("line one") && after.contains("line two"));
        assert_eq!(before.lines().nth(24), after.lines().nth(24));
        assert!(after.contains("~/Code/bucle") && after.contains("Ctrl+C quit"));
        view.scroll = u16::MAX;
        let oldest = contents(&mut view, 104)?;
        assert!(oldest.contains("Prompt 0") && !oldest.contains("Prompt 9"));
        assert_eq!(after.lines().nth(24), oldest.lines().nth(24));
        Ok(())
    }

    #[test]
    fn working_indicators_only_show_while_busy() -> Result<()> {
        let mut view = ChatView::new(session_info(2048));
        view.location = "~/Code/bucle".to_owned();
        view.turns.push(Turn {
            prompt: "Hello".to_owned(),
            answer: String::new(),
            phase: Phase::Decode,
            progress: Progress::default(),
            first_text: None,
            input_tokens: 0,
            thinking: String::new(),
            show_thinking: false,
        });
        view.busy = true;
        let screen = contents(&mut view, 104)?;
        let stats_row = screen
            .lines()
            .position(|row| row.contains("tok/s"))
            .context("stats line")?;
        let working_row = screen
            .lines()
            .position(|row| row.contains("Working"))
            .context("working status")?;
        assert_eq!(working_row, stats_row + 2);
        assert!(!screen.contains("| generating"));
        assert!(screen.lines().nth(24).is_some_and(|row| {
            row.contains("Esc interrupt")
                && row.find("~/Code/bucle").is_some_and(|column| column >= 76)
        }));
        view.update(Update::Done {
            phase: Phase::Done,
            elapsed: Duration::from_secs(1),
        })?;
        let screen = contents(&mut view, 104)?;
        assert!(!screen.contains("Working") && !screen.contains("Esc interrupt"));
        assert!(!contents(&mut view, 68)?.contains("~/Code/bucle"));
        Ok(())
    }

    #[test]
    fn terminal_text_strips_control_sequences() {
        assert_eq!(display_text("hi\x1b[2J\tthere\n"), "hi[2J there\n");
    }

    #[test]
    fn thinking_can_be_opened_live_and_stays_available_after_answer() -> Result<()> {
        let mut view = ChatView::new(session_info(2048));
        view.turns.push(Turn {
            prompt: "Hello".to_owned(),
            answer: String::new(),
            phase: Phase::Decode,
            progress: Progress::default(),
            first_text: None,
            input_tokens: 0,
            thinking: String::new(),
            show_thinking: false,
        });
        view.update(Update::Text(
            Channel::Reasoning,
            "draft thoughts".to_owned(),
            Duration::from_secs(1),
        ))?;
        let screen = contents(&mut view, 104)?;
        assert!(screen.contains("Thinking...  show") && !screen.contains("draft thoughts"));
        assert!(screen.contains("first text pending"));
        let (header, _) = view
            .thinking_headers
            .first()
            .copied()
            .context("thinking header")?;
        view.toggle_thinking(Position::new(header.x, header.y));
        let screen = contents(&mut view, 104)?;
        assert!(screen.contains("Thinking...  hide") && screen.contains("draft thoughts"));
        view.update(Update::Text(
            Channel::Answer,
            "Hi".to_owned(),
            Duration::from_secs(2),
        ))?;
        view.update(Update::Done {
            phase: Phase::Limit,
            elapsed: Duration::from_secs(3),
        })?;
        let screen = contents(&mut view, 104)?;
        assert!(screen.contains("> Thinking  hide") && screen.contains("first text 2.0s"));
        let stats_row = screen
            .lines()
            .position(|row| row.contains("first text 2.0s"))
            .context("stats row")?;
        let notice_row = screen
            .lines()
            .position(|row| row.contains("Token limit reached"))
            .context("limit notice row")?;
        assert_eq!(notice_row, stats_row + 2);
        assert!(!screen.contains("Thinking..."));
        let (header, _) = view
            .thinking_headers
            .first()
            .copied()
            .context("finished thinking header")?;
        view.toggle_thinking(Position::new(header.x, header.y));
        assert!(!contents(&mut view, 104)?.contains("draft thoughts"));
        Ok(())
    }

    #[test]
    fn terminal_surfaces_use_reference_colors() -> Result<()> {
        let mut view = ChatView::new(session_info(2048));
        let mut terminal = Terminal::new(TestBackend::new(104, 16))?;
        terminal.draw(|frame| view.draw(frame))?;
        let buffer = terminal.backend().buffer();
        let cell = |x: u16, y: u16| buffer.cell((x, y)).context("test terminal cell");
        assert_eq!(cell(0, 0)?.bg, BACKGROUND);
        assert_eq!(cell(90, 8)?.bg, PANEL);
        assert_eq!(cell(5, 11)?.bg, SHADE);
        assert_eq!(cell(2, 11)?.fg, ACCENT);
        assert_eq!(cell(2, 11)?.symbol(), "\u{2503}");
        assert_eq!(cell(90, 11)?.bg, PANEL);
        Ok(())
    }
}
