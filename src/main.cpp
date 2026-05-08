#include <SFML/Graphics.hpp>

#include <array>
#include <memory>
#include <optional>
#include <random>
#include <cmath>
#include <filesystem>
#include <thread>
#include <string_view>
#include <string>
#include <vector>
#include <algorithm>

#include "ai_factory.hpp"
#include "ai_system.hpp"
#include "chess.hpp"
#include "network_match.hpp"
#include "training_system.hpp"

namespace {

constexpr int kWindowWidth = 940;
constexpr int kWindowHeight = 860;
constexpr int kBoardSide = 8;
// Top-down projection tuned for training visibility (Apple-like board readout).
constexpr bool kTopDownView = true;
constexpr float kPerspective = 0.0f;
constexpr float kDepthLift = 0.f;
constexpr float kDepthSkew = 0.f;
constexpr float kBoardHeight = 1.0f;
constexpr float kFloorHeight = 58.f;
constexpr int kPort = 5555;
constexpr int kTrainingBatchSize = 3;
constexpr int kTrainAutoDelayMs = 50;
constexpr int kTrainMaxPlyPerMatch = 1000;
constexpr int kTrainTurboBurstPly = 96;
constexpr int kTrainTurboFrameBudgetMs = 10;
constexpr int kTrainingStatusRefreshMs = 120;
constexpr int kTrainingHistoryRefreshMs = 700;
constexpr int kAutosaveEveryMatches = 5;
constexpr int kAutoMergeEveryMatches = 100;
constexpr char kModelsDir[] = "models";
constexpr char kTrainingDir[] = "training";
constexpr std::size_t kAgentKindCount = 5;

// AppMode controls allowed actions and HUD/flow.
enum class AppMode { Menu, Local, VsAi, NetworkHost, NetworkJoin, Train };

struct Button {
    sf::RectangleShape bg;
    sf::Text label;
    std::string id;
};

struct MenuLayout {
    sf::FloatRect panel;
    sf::Vector2f titlePos;
    sf::Vector2f subtitlePos;
    sf::Vector2f footerPos;
    unsigned titleSize = 44;
    unsigned subtitleSize = 17;
    unsigned footerSize = 15;
};

struct GameLayout {
    float windowWidth = static_cast<float>(kWindowWidth);
    float windowHeight = static_cast<float>(kWindowHeight);
    float margin = 16.f;
    float boardLeft = 174.f;
    float boardTop = 138.f;
    float boardSize = 592.f;
    float infoY = 742.f;
    sf::FloatRect trainingPanel;
};

struct AiTypeStats {
    int wins = 0;
    int draws = 0;
    int losses = 0;
    int asWhite = 0;
    int asBlack = 0;
    double pointsTotal = 0.0;
};

struct TrainingScoreboard {
    int totalMatches = 0;
    int whiteWins = 0;
    int blackWins = 0;
    int draws = 0;
    std::array<AiTypeStats, kAgentKindCount> byType{};
};

struct TrainingUiState {
    bool running = false;
    bool showAnimations = true;
    bool turboMode = false;
    bool boardComputeAggressive = true;
    int delayMs = kTrainAutoDelayMs;
    int burstPly = kTrainTurboBurstPly;
    int batchSize = kTrainingBatchSize;
};

struct TrainingControlButton {
    sf::FloatRect bounds;
    std::string id;
    std::string label;
    bool highlighted = false;
};

float gWindowWidth = static_cast<float>(kWindowWidth);
float gWindowHeight = static_cast<float>(kWindowHeight);
float gBoardOriginX = 174.f;
float gBoardOriginY = 138.f;
float gCellDx = 74.f;
float gCellDy = 74.f;
float gHorizonY = 156.f;
float gHorizonLength = 860.f;
float gHorizonOffset = 40.f;
float gInfoY = 742.f;

sf::Color tileLight() { return sf::Color(236, 218, 185); }
sf::Color tileDark() { return sf::Color(126, 88, 52); }

sf::Color pieceFill(chess::Side side) {
    return side == chess::Side::White ? sf::Color(252, 251, 244) : sf::Color(28, 28, 33);
}

sf::Color pieceStroke(chess::Side side) {
    return side == chess::Side::White ? sf::Color(80, 80, 92) : sf::Color(225, 225, 230);
}

std::size_t kindIndex(ai::AgentKind kind) {
    return static_cast<std::size_t>(kind);
}

std::array<ai::AgentKind, kAgentKindCount> allAgentKinds() {
    return {ai::AgentKind::Random,
            ai::AgentKind::Material,
            ai::AgentKind::QLearning,
            ai::AgentKind::Hybrid,
            ai::AgentKind::BoardCompute};
}

int typeGames(const AiTypeStats& stats) {
    return stats.wins + stats.draws + stats.losses;
}

void registerMatchInScoreboard(TrainingScoreboard& board,
                               ai::AgentKind whiteKind,
                               ai::AgentKind blackKind,
                               double whitePoints,
                               double blackPoints,
                               std::optional<chess::Side> winner) {
    auto& whiteStats = board.byType[kindIndex(whiteKind)];
    auto& blackStats = board.byType[kindIndex(blackKind)];

    ++board.totalMatches;
    ++whiteStats.asWhite;
    ++blackStats.asBlack;
    whiteStats.pointsTotal += whitePoints;
    blackStats.pointsTotal += blackPoints;

    if (!winner.has_value()) {
        ++board.draws;
        ++whiteStats.draws;
        ++blackStats.draws;
        return;
    }

    if (*winner == chess::Side::White) {
        ++board.whiteWins;
        ++whiteStats.wins;
        ++blackStats.losses;
        return;
    }

    ++board.blackWins;
    ++whiteStats.losses;
    ++blackStats.wins;
}

std::string clampText(const std::string& text, std::size_t maxChars) {
    if (text.size() <= maxChars) {
        return text;
    }
    if (maxChars <= 3) {
        return text.substr(0, maxChars);
    }
    return text.substr(0, maxChars - 3) + "...";
}

MenuLayout computeMenuLayout(float windowWidth, float windowHeight) {
    MenuLayout out;
    const float margin = std::clamp(std::min(windowWidth, windowHeight) * 0.03f, 10.f, 32.f);
    const float maxPanelWidth = std::max(160.f, windowWidth - margin * 2.f);
    const float maxPanelHeight = std::max(160.f, windowHeight - margin * 2.f);
    float panelWidth = std::min(windowWidth * 0.78f, maxPanelWidth);
    float panelHeight = std::min(windowHeight * 0.74f, maxPanelHeight);
    panelWidth = (maxPanelWidth >= 360.f) ? std::max(360.f, panelWidth) : maxPanelWidth;
    panelHeight = (maxPanelHeight >= 360.f) ? std::max(360.f, panelHeight) : maxPanelHeight;

    out.panel = {
        (windowWidth - panelWidth) * 0.5f,
        (windowHeight - panelHeight) * 0.5f,
        panelWidth,
        panelHeight
    };

    out.titleSize = static_cast<unsigned>(std::clamp(panelHeight * 0.075f, 26.f, 50.f));
    out.subtitleSize = static_cast<unsigned>(std::clamp(panelHeight * 0.033f, 14.f, 22.f));
    out.footerSize = static_cast<unsigned>(std::clamp(panelHeight * 0.029f, 12.f, 18.f));

    out.titlePos = {out.panel.left + panelWidth * 0.06f, out.panel.top + panelHeight * 0.05f};
    out.subtitlePos = {out.panel.left + panelWidth * 0.063f, out.panel.top + panelHeight * 0.145f};
    out.footerPos = {out.panel.left + panelWidth * 0.06f, out.panel.top + panelHeight * 0.92f};
    return out;
}

GameLayout computeGameLayout(float windowWidth, float windowHeight, bool trainingMode) {
    GameLayout out;
    out.windowWidth = windowWidth;
    out.windowHeight = windowHeight;
    out.margin = std::clamp(std::min(windowWidth, windowHeight) * 0.02f, 8.f, 28.f);

    const float hudArea = std::clamp(windowHeight * 0.17f, 86.f, 170.f);
    const float panelGap = trainingMode ? std::clamp(windowWidth * 0.012f, 8.f, 28.f) : 0.f;
    float panelWidth = 0.f;
    if (trainingMode) {
        const float maxPanel = std::max(80.f, windowWidth * 0.46f);
        const float clampedMax = std::min(460.f, maxPanel);
        if (clampedMax <= 220.f) {
            panelWidth = clampedMax;
        } else {
            panelWidth = std::clamp(windowWidth * 0.30f, 220.f, clampedMax);
        }
    }

    const float boardAreaWidth = std::max(80.f, windowWidth - out.margin * 2.f - panelWidth - panelGap);
    const float boardAreaHeight = std::max(80.f, windowHeight - out.margin * 2.f - hudArea);
    out.boardSize = std::min(boardAreaWidth, boardAreaHeight);
    if (out.boardSize >= 220.f) {
        out.boardSize = std::max(220.f, out.boardSize);
    }
    out.boardLeft = out.margin + std::max(0.f, (boardAreaWidth - out.boardSize) * 0.5f);
    out.boardTop = out.margin + std::max(0.f, (boardAreaHeight - out.boardSize) * 0.5f);
    out.infoY = out.boardTop + out.boardSize + std::max(10.f, out.margin * 0.8f);

    if (trainingMode) {
        out.trainingPanel = {out.boardLeft + out.boardSize + panelGap, out.boardTop, panelWidth, out.boardSize};
    }

    return out;
}

void applyGameLayout(const GameLayout& layout) {
    gWindowWidth = layout.windowWidth;
    gWindowHeight = layout.windowHeight;
    gBoardOriginX = layout.boardLeft;
    gBoardOriginY = layout.boardTop;
    gCellDx = layout.boardSize / static_cast<float>(kBoardSide);
    gCellDy = gCellDx;
    gHorizonY = gBoardOriginY + gCellDy * 0.25f;
    gHorizonLength = layout.boardSize + 220.f;
    gHorizonOffset = 0.f;
    gInfoY = layout.infoY;
}

/**
 * @brief Load a usable font on macOS.
 */
bool loadUiFont(sf::Font& font) {
    return font.loadFromFile("/System/Library/Fonts/Supplemental/Arial Unicode.ttf") ||
           font.loadFromFile("/System/Library/Fonts/Supplemental/Arial.ttf") ||
           font.loadFromFile("/System/Library/Fonts/Supplemental/Times New Roman.ttf") ||
           font.loadFromFile("/System/Library/Fonts/Supplemental/Courier New.ttf") ||
           font.loadFromFile("/System/Library/Fonts/Supplemental/GillSans.ttc") ||
           font.loadFromFile("/System/Library/Fonts/Supplemental/PTSans.ttc") ||
           font.loadFromFile("/System/Library/Fonts/Supplemental/PTSerif.ttc") ||
           font.loadFromFile("/Library/Fonts/Arial.ttf") ||
           font.loadFromFile("/Library/Fonts/Arial Unicode.ttf") ||
           font.loadFromFile("/Library/Fonts/Apple Symbols.ttf") ||
           font.loadFromFile("/System/Library/Fonts/NewYork.ttf") ||
           font.loadFromFile("/System/Library/Fonts/SFNS.ttf");
}

/**
 * @brief Center pixel for a board square.
 */
sf::Color tone(sf::Color c, float factor) {
    const float r = std::min(255.f, std::max(0.f, c.r * factor));
    const float g = std::min(255.f, std::max(0.f, c.g * factor));
    const float b = std::min(255.f, std::max(0.f, c.b * factor));
    return sf::Color(static_cast<sf::Uint8>(r), static_cast<sf::Uint8>(g), static_cast<sf::Uint8>(b), c.a);
}

float tileDepth(const chess::Vec2<int>& square) {
    return kTopDownView ? 0.f : static_cast<float>(square.row + square.col) / (2.f * (kBoardSide - 1));
}

float tileDepth(float row, float col) {
    if (kTopDownView) {
        return 0.f;
    }
    return std::clamp((row + col) / (2.f * (kBoardSide - 1)), 0.f, 1.f);
}

float tileScale(const chess::Vec2<int>& square) {
    if (kTopDownView) {
        return 1.f;
    }
    return std::max(0.93f, 1.f - kPerspective * tileDepth(square));
}

sf::Vector2f projectIso(float row, float col) {
    if (kTopDownView) {
        return {gBoardOriginX + col * gCellDx, gBoardOriginY + row * gCellDy};
    }

    const auto depth = tileDepth(row, col);
    const float perspective = 1.f - kPerspective * depth;
    const float stretch = 1.f + kDepthSkew * depth * 0.06f;

    const float x = gBoardOriginX + (col - row) * gCellDx * perspective * stretch;
    const float y = gHorizonY + (row + col) * gCellDy * perspective + kDepthLift * depth;
    return {x, y};
}

sf::Vector2f squareCenter(const chess::Vec2<int>& square) {
    return projectIso(static_cast<float>(square.row) + 0.5f, static_cast<float>(square.col) + 0.5f);
}

std::array<sf::Vector2f, 4> tilePolygon(const chess::Vec2<int>& square) {
    return {
        projectIso(static_cast<float>(square.row), static_cast<float>(square.col)),
        projectIso(static_cast<float>(square.row), static_cast<float>(square.col + 1)),
        projectIso(static_cast<float>(square.row + 1), static_cast<float>(square.col + 1)),
        projectIso(static_cast<float>(square.row + 1), static_cast<float>(square.col)),
    };
}

float edgeCross(const sf::Vector2f& a, const sf::Vector2f& b, const sf::Vector2f& c) {
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

bool pointInTriangle(const sf::Vector2f& p, const sf::Vector2f& a, const sf::Vector2f& b, const sf::Vector2f& c) {
    const float c1 = edgeCross(a, b, p);
    const float c2 = edgeCross(b, c, p);
    const float c3 = edgeCross(c, a, p);
    return (c1 >= 0.f && c2 >= 0.f && c3 >= 0.f) || (c1 <= 0.f && c2 <= 0.f && c3 <= 0.f);
}

bool pointInTile(const sf::Vector2f& p, const std::array<sf::Vector2f, 4>& tile) {
    return pointInTriangle(p, tile[0], tile[1], tile[2]) || pointInTriangle(p, tile[0], tile[2], tile[3]);
}

float sqDist(const sf::Vector2f& a, const sf::Vector2f& b) {
    const float dx = a.x - b.x;
    const float dy = a.y - b.y;
    return dx * dx + dy * dy;
}

void drawIsoTile(sf::RenderWindow& window, int row, int col, bool light) {
    const auto color = light ? tileLight() : tileDark();
    const auto poly = tilePolygon({row, col});
    const float shading = kTopDownView ? 1.f : (1.f - 0.16f * tileDepth({row, col}));
    const sf::Color topColor = tone(color, kTopDownView ? 1.02f : shading + 0.08f);
    const sf::Color strokeColor = sf::Color(0, 0, 0, kTopDownView ? 70 : 35);
    sf::ConvexShape top;
    top.setPointCount(4);
    for (int i = 0; i < 4; ++i) {
        top.setPoint(i, poly[i]);
    }
    top.setFillColor(topColor);
    top.setOutlineColor(strokeColor);
    top.setOutlineThickness(1.2f);
    window.draw(top);

    if (kTopDownView) {
        return;
    }

    const sf::Vector2f drop{0.f, std::max(0.8f, kBoardHeight * (0.45f + tileDepth({row, col}) * 0.4f))};

    sf::ConvexShape sideRight;
    sideRight.setPointCount(4);
    sideRight.setPoint(0, poly[1]);
    sideRight.setPoint(1, poly[2]);
    sideRight.setPoint(2, {poly[2].x, poly[2].y + drop.y});
    sideRight.setPoint(3, {poly[1].x, poly[1].y + drop.y});
    sideRight.setFillColor(tone(color, shading - 0.18f));
    sideRight.setOutlineColor(tone(color, shading - 0.10f));
    sideRight.setOutlineThickness(0.8f);
    window.draw(sideRight);

    sf::ConvexShape sideLeft;
    sideLeft.setPointCount(4);
    sideLeft.setPoint(0, poly[2]);
    sideLeft.setPoint(1, poly[3]);
    sideLeft.setPoint(2, {poly[3].x, poly[3].y + drop.y});
    sideLeft.setPoint(3, {poly[2].x, poly[2].y + drop.y});
    sideLeft.setFillColor(tone(color, shading - 0.06f));
    sideLeft.setOutlineColor(tone(color, shading));
    sideLeft.setOutlineThickness(0.8f);
    window.draw(sideLeft);
}

void drawTileOverlay(sf::RenderWindow& window, const chess::Vec2<int>& square, sf::Color fill) {
    const auto poly = tilePolygon(square);
    sf::ConvexShape overlay;
    overlay.setPointCount(4);
    for (int i = 0; i < 4; ++i) {
        overlay.setPoint(i, poly[i]);
    }
    overlay.setFillColor(sf::Color(0, 0, 0, 0));
    overlay.setOutlineColor(fill);
    overlay.setOutlineThickness(2.6f);
    window.draw(overlay);

    const auto center = squareCenter(square);
    sf::CircleShape glow{14.f};
    glow.setOrigin(14.f, 14.f);
    glow.setScale(tileScale(square), tileScale(square));
    glow.setPosition(center.x, center.y);
    glow.setFillColor(sf::Color(fill.r, fill.g, fill.b, 28));
    window.draw(glow);
}

void drawHorizon(sf::RenderWindow& window) {
    if (kTopDownView) {
        return;
    }
    sf::RectangleShape line(sf::Vector2f{gHorizonLength, 2.4f});
    line.setPosition(gBoardOriginX - gHorizonLength / 2.f + gHorizonOffset, gHorizonY - 2.f);
    line.setRotation(-2.f);
    line.setFillColor(sf::Color(255, 255, 255, 74));
    window.draw(line);

    for (int i = 0; i < 10; ++i) {
        sf::RectangleShape rail(sf::Vector2f{10.f, 1.6f});
        rail.setOrigin(0.f, 0.8f);
        rail.setFillColor(sf::Color(255, 255, 255, static_cast<sf::Uint8>(20 + 2 * i)));
        const float t = i / 9.f;
        rail.setPosition(
            gBoardOriginX - gHorizonLength / 2.f + gHorizonOffset + t * gHorizonLength,
            gHorizonY - 6.f + std::sin(t * 3.141592f) * 3.f
        );
        window.draw(rail);
    }
}

void drawBackground(sf::RenderWindow& window) {
    sf::VertexArray sky(sf::TriangleStrip, 4);
    sky[0] = sf::Vertex({0.f, 0.f}, sf::Color(12, 14, 20));
    sky[1] = sf::Vertex({gWindowWidth, 0.f}, sf::Color(15, 18, 30));
    sky[2] = sf::Vertex({0.f, gBoardOriginY}, sf::Color(24, 27, 38));
    sky[3] = sf::Vertex({gWindowWidth, gBoardOriginY}, sf::Color(24, 27, 38));
    window.draw(sky);

    sf::VertexArray floor(sf::TriangleStrip, 4);
    floor[0] = sf::Vertex({0.f, gBoardOriginY}, sf::Color(40, 43, 56));
    floor[1] = sf::Vertex({gWindowWidth, gBoardOriginY}, sf::Color(42, 42, 54));
    floor[2] = sf::Vertex({0.f, gWindowHeight}, sf::Color(22, 22, 27));
    floor[3] = sf::Vertex({gWindowWidth, gWindowHeight}, sf::Color(14, 14, 18));
    window.draw(floor);

    sf::RectangleShape strip(sf::Vector2f(gWindowWidth, std::max(24.f, kFloorHeight)));
    strip.setPosition(0.f, gBoardOriginY + gCellDy * 3.5f);
    strip.setFillColor(sf::Color(0, 0, 0, 120));
    window.draw(strip);
}

sf::String toSfString(const std::string_view utf8Text) {
    return sf::String::fromUtf8(utf8Text.begin(), utf8Text.end());
}

/**
 * @brief Draw a piece as geometric glyphs (no text rendering needed).
 */
void drawPawn(sf::RenderWindow& window, const sf::Vector2f& c, sf::Color fill, sf::Color stroke, float scale) {
    const float body = 16.f * scale;
    const float lift = std::max(6.f, 16.f * scale);
    sf::CircleShape shadow(body);
    shadow.setOrigin(body, body);
    shadow.setScale(1.0f, 0.34f + 0.05f * (1.f - scale));
    shadow.setPosition(c.x, c.y + (24.f * scale + 8.f));
    shadow.setFillColor(sf::Color(0, 0, 0, 65));
    shadow.setFillColor(sf::Color(0, 0, 0, static_cast<sf::Uint8>(55 + 20 * scale)));
    window.draw(shadow);

    sf::CircleShape bodyShape(body);
    bodyShape.setOrigin(body, body);
    bodyShape.setPosition(c.x, c.y + lift * 0.5f);
    bodyShape.setScale(1.f, 1.18f);
    bodyShape.setFillColor(fill);
    bodyShape.setOutlineColor(stroke);
    bodyShape.setOutlineThickness(1.8f * scale);
    window.draw(bodyShape);

    sf::CircleShape crown(body * 0.62f);
    crown.setOrigin(body * 0.62f, body * 0.62f);
    crown.setPosition(c.x, c.y - body * 0.45f);
    crown.setFillColor(tone(fill, 0.96f));
    crown.setOutlineColor(stroke);
    crown.setOutlineThickness(1.8f * scale);
    window.draw(crown);
}

void drawRook(sf::RenderWindow& window, const sf::Vector2f& c, sf::Color fill, sf::Color stroke, float scale) {
    sf::CircleShape shadow(18.f * scale);
    shadow.setOrigin(18.f * scale, 18.f * scale);
    shadow.setPosition(c.x, c.y + (24.f * scale + 10.f));
    shadow.setScale(1.5f, 0.35f);
    shadow.setFillColor(sf::Color(0, 0, 0, 55));
    window.draw(shadow);

    sf::RectangleShape base(sf::Vector2f{46.f * scale, 32.f * scale});
    base.setOrigin(base.getSize().x * 0.5f, base.getSize().y * 0.5f);
    base.setPosition(c.x, c.y + 5.f * scale);
    base.setFillColor(tone(fill, 0.95f + 0.03f * scale));
    base.setOutlineColor(stroke);
    base.setOutlineThickness(1.6f * scale);
    window.draw(base);

    sf::RectangleShape crest(sf::Vector2f(40.f * scale, 8.f * scale));
    crest.setOrigin(crest.getSize().x * 0.5f, crest.getSize().y * 0.5f);
    crest.setPosition(c.x, c.y - 14.f * scale);
    crest.setFillColor(tone(fill, 1.02f));
    crest.setOutlineColor(stroke);
    crest.setOutlineThickness(1.6f * scale);
    window.draw(crest);

    for (int i = -2; i <= 2; ++i) {
        sf::RectangleShape turret(sf::Vector2f(6.f * scale, 12.f * scale));
        turret.setOrigin(turret.getSize().x * 0.5f, 0.f);
        turret.setPosition(c.x + static_cast<float>(i * 8 * scale), c.y - 22.f * scale);
        turret.setFillColor(fill);
        turret.setOutlineColor(stroke);
        turret.setOutlineThickness(1.2f * scale);
        window.draw(turret);
    }
}

void drawBishop(sf::RenderWindow& window, const sf::Vector2f& c, sf::Color fill, sf::Color stroke, float scale) {
    sf::CircleShape body(18.f * scale);
    body.setOrigin(18.f * scale, 18.f * scale);
    body.setPosition(c.x, c.y + 10.f * scale);
    body.setScale(0.95f, 1.25f);
    body.setFillColor(fill);
    body.setOutlineColor(stroke);
    body.setOutlineThickness(1.8f * scale);
    window.draw(body);

    sf::CircleShape top(9.f * scale);
    top.setOrigin(9.f * scale, 9.f * scale);
    top.setPosition(c.x, c.y - 12.f * scale);
    top.setFillColor(fill);
    top.setOutlineColor(stroke);
    top.setOutlineThickness(1.8f * scale);
    window.draw(top);

    sf::RectangleShape cross(sf::Vector2f(2.5f * scale, 10.f * scale));
    cross.setOrigin(1.25f * scale, 10.f * scale);
    cross.setPosition(c.x, c.y - 11.f * scale);
    cross.setFillColor(stroke);
    window.draw(cross);
}

void drawKnight(sf::RenderWindow& window, const sf::Vector2f& c, sf::Color fill, sf::Color stroke, float scale) {
    sf::CircleShape shadow(16.f * scale);
    shadow.setOrigin(16.f * scale, 16.f * scale);
    shadow.setPosition(c.x, c.y + 24.f * scale + 4.f);
    shadow.setScale(1.5f, 0.35f);
    shadow.setFillColor(sf::Color(0, 0, 0, 55));
    window.draw(shadow);

    sf::ConvexShape hoof;
    hoof.setPointCount(4);
    hoof.setPoint(0, sf::Vector2f(-16.f * scale, 16.f * scale));
    hoof.setPoint(1, sf::Vector2f(-16.f * scale, -4.f * scale));
    hoof.setPoint(2, sf::Vector2f(4.f * scale, -14.f * scale));
    hoof.setPoint(3, sf::Vector2f(18.f * scale, 16.f * scale));
    hoof.setPosition(c);
    hoof.setFillColor(fill);
    hoof.setOutlineColor(stroke);
    hoof.setOutlineThickness(1.8f * scale);
    window.draw(hoof);

    sf::CircleShape face(9.f * scale);
    face.setOrigin(9.f * scale, 9.f * scale);
    face.setPosition(c.x + 2.f * scale, c.y - 12.f * scale);
    face.setFillColor(fill);
    face.setOutlineColor(stroke);
    face.setOutlineThickness(1.8f * scale);
    window.draw(face);
}

void drawQueen(sf::RenderWindow& window, const sf::Vector2f& c, sf::Color fill, sf::Color stroke, float scale) {
    sf::CircleShape shadow(16.f * scale);
    shadow.setOrigin(16.f * scale, 16.f * scale);
    shadow.setPosition(c.x, c.y + 22.f * scale + 6.f);
    shadow.setScale(1.8f, 0.35f);
    shadow.setFillColor(sf::Color(0, 0, 0, 55));
    window.draw(shadow);

    sf::CircleShape body(18.f * scale);
    body.setOrigin(18.f * scale, 18.f * scale);
    body.setPosition(c.x, c.y + 10.f * scale);
    body.setScale(1.f, 1.1f);
    body.setFillColor(fill);
    body.setOutlineColor(stroke);
    body.setOutlineThickness(1.8f * scale);
    window.draw(body);

    sf::CircleShape crown(4.f * scale);
    crown.setOrigin(4.f * scale, 4.f * scale);
    for (int i = -2; i <= 2; ++i) {
        crown.setPosition(c.x + static_cast<float>(i * 7) * scale, c.y - 22.f * scale);
        window.draw(crown);
    }
    crown.setPosition(c.x, c.y - 30.f * scale);
    window.draw(crown);
}

void drawKing(sf::RenderWindow& window, const sf::Vector2f& c, sf::Color fill, sf::Color stroke, float scale) {
    sf::CircleShape shadow(16.f * scale);
    shadow.setOrigin(16.f * scale, 16.f * scale);
    shadow.setPosition(c.x, c.y + 22.f * scale + 6.f);
    shadow.setScale(1.8f, 0.35f);
    shadow.setFillColor(sf::Color(0, 0, 0, 55));
    window.draw(shadow);

    sf::CircleShape body(18.f * scale);
    body.setOrigin(18.f * scale, 18.f * scale);
    body.setPosition(c.x, c.y + 9.f * scale);
    body.setScale(1.f, 1.05f);
    body.setFillColor(fill);
    body.setOutlineColor(stroke);
    body.setOutlineThickness(1.8f * scale);
    window.draw(body);

    sf::RectangleShape stem(sf::Vector2f(4.f * scale, 14.f * scale));
    stem.setOrigin(2.f, 14.f);
    stem.setPosition(c.x, c.y - 10.f * scale);
    stem.setFillColor(stroke);
    window.draw(stem);

    sf::RectangleShape bar(sf::Vector2f(20.f * scale, 4.f * scale));
    bar.setOrigin(10.f * scale, 2.f * scale);
    bar.setPosition(c.x, c.y - 22.f * scale);
    bar.setFillColor(stroke);
    window.draw(bar);
}

void drawPiece(sf::RenderWindow& window, const chess::Vec2<int>& pos, const chess::Piece& piece) {
    const auto c = squareCenter(pos);
    const auto fill = pieceFill(piece.side);
    const auto stroke = pieceStroke(piece.side);
    const float scale = tileScale(pos);

    switch (piece.kind) {
        case chess::PieceKind::Pawn:
            drawPawn(window, c, fill, stroke, scale);
            break;
        case chess::PieceKind::Rook:
            drawRook(window, c, fill, stroke, scale);
            break;
        case chess::PieceKind::Bishop:
            drawBishop(window, c, fill, stroke, scale);
            break;
        case chess::PieceKind::Knight:
            drawKnight(window, c, fill, stroke, scale);
            break;
        case chess::PieceKind::Queen:
            drawQueen(window, c, fill, stroke, scale);
            break;
        case chess::PieceKind::King:
            drawKing(window, c, fill, stroke, scale);
            break;
    }
}

/**
 * @brief Translate mouse pixel to board coordinate.
 */
std::optional<chess::Vec2<int>> boardCoordinate(int x, int y) {
    const sf::Vector2f p{static_cast<float>(x), static_cast<float>(y)};
    float bestDist = 1e9f;
    std::optional<chess::Vec2<int>> best;

    for (int row = 0; row < kBoardSide; ++row) {
        for (int col = 0; col < kBoardSide; ++col) {
            const auto poly = tilePolygon({row, col});
            if (pointInTile(p, poly)) {
                return chess::Vec2<int>{row, col};
            }

            const auto center = squareCenter({row, col});
            const float dist = sqDist(p, center);
            if (dist < bestDist) {
                bestDist = dist;
                best = chess::Vec2<int>{row, col};
            }
        }
    }

    const float pickRadius = std::max(24.f, gCellDx * 0.6f);
    if (bestDist < pickRadius * pickRadius) {
        return best;
    }
    return std::nullopt;
}

/**
 * @brief Build menu controls.
 */
std::vector<Button> buildMenu(sf::Font& font) {
    const std::array<std::string, 5> labels = {
        "1. Duel local (2 joueurs)",
        "2. Jouer contre une IA",
        "3. Ligue d'entrainement IA",
        "4. Reseau - Hote",
        "5. Reseau - Rejoindre"
    };

    const std::array<std::string, 5> ids = {"local", "vs_ai", "train", "host", "join"};

    std::vector<Button> buttons;
    for (int i = 0; i < 5; ++i) {
        Button b;
        b.id = ids[i];
        b.bg.setFillColor(sf::Color(static_cast<sf::Uint8>(30 + i * 4),
                                    static_cast<sf::Uint8>(34 + i * 4),
                                    static_cast<sf::Uint8>(45 + i * 5)));
        b.bg.setOutlineColor(sf::Color(220, 228, 240));
        b.bg.setOutlineThickness(1.6f);

        b.label.setFont(font);
        b.label.setFillColor(sf::Color(242, 246, 255));
        b.label.setString(toSfString(labels[i]));

        buttons.push_back(std::move(b));
    }
    return buttons;
}

void layoutMenuButtons(std::vector<Button>& buttons, const MenuLayout& layout) {
    if (buttons.empty()) {
        return;
    }

    const float horizontalPadding = std::max(20.f, layout.panel.width * 0.055f);
    const float topOffset = std::max(82.f, layout.panel.height * 0.23f);
    const float bottomOffset = std::max(66.f, layout.panel.height * 0.13f);
    const float buttonGap = std::max(10.f, layout.panel.height * 0.022f);

    const float availableHeight = std::max(120.f, layout.panel.height - topOffset - bottomOffset);
    const float buttonHeight = std::max(36.f, (availableHeight - buttonGap * (buttons.size() - 1)) / buttons.size());
    const float buttonWidth = std::max(220.f, layout.panel.width - 2.f * horizontalPadding);
    const float startX = layout.panel.left + horizontalPadding;
    float y = layout.panel.top + topOffset;

    const unsigned labelSize = static_cast<unsigned>(std::clamp(layout.panel.height * 0.045f, 15.f, 28.f));
    for (auto& button : buttons) {
        button.bg.setPosition(startX, y);
        button.bg.setSize({buttonWidth, buttonHeight});
        button.label.setCharacterSize(labelSize);

        const auto bounds = button.label.getLocalBounds();
        button.label.setPosition(startX + buttonWidth * 0.04f,
                                 y + (buttonHeight - bounds.height) * 0.5f - bounds.top);
        y += buttonHeight + buttonGap;
    }
}

ai::AgentKind nextAgentKind(ai::AgentKind kind) {
    const int idx = static_cast<int>(kind);
    const int next = (idx + 1) % static_cast<int>(kAgentKindCount);
    return static_cast<ai::AgentKind>(next);
}

std::vector<TrainingControlButton> buildTrainingControlButtons(const sf::FloatRect& panel,
                                                               const TrainingUiState& ui,
                                                               ai::AgentKind whiteKind,
                                                               ai::AgentKind blackKind) {
    if (panel.width < 140.f || panel.height < 160.f) {
        return {};
    }

    const float controlsPad = std::max(8.f, panel.width * 0.06f);
    const float controlsGap = std::max(6.f, panel.height * 0.008f);
    const float controlsHeight = std::clamp(panel.height * 0.43f, 200.f, panel.height - 140.f);
    const float controlsTop = panel.top + panel.height - controlsHeight - controlsPad;
    const float contentWidth = panel.width - controlsPad * 2.f;
    const float columnGap = std::max(6.f, contentWidth * 0.03f);
    const float colWidth = (contentWidth - columnGap) * 0.5f;

    struct Spec {
        std::string id;
        std::string label;
        bool highlighted = false;
    };

    const std::vector<Spec> specs = {
        {"train_toggle_run", ui.running ? "Pause IA" : "Lancer IA", ui.running},
        {"train_reset_match", "Reset Match", false},
        {"train_toggle_anim", ui.showAnimations ? "Anim: ON" : "Anim: OFF", ui.showAnimations},
        {"train_toggle_turbo", ui.turboMode ? "Turbo: ON" : "Turbo: OFF", ui.turboMode},
        {"train_delay_dec", "Delay -", false},
        {"train_delay_inc", "Delay +", false},
        {"train_white_cycle", "IA Blanc: " + ai::agentKindLabel(whiteKind), false},
        {"train_black_cycle", "IA Noir: " + ai::agentKindLabel(blackKind), false},
        {"train_burst_dec", "Burst -", false},
        {"train_burst_inc", "Burst +", false},
        {"train_batch", "Batch x" + std::to_string(ui.batchSize), false},
        {"train_merge", "Merge", false},
        {"train_league", "League", false},
        {"train_toggle_audacity", ui.boardComputeAggressive ? "Audace: ON" : "Audace: OFF", ui.boardComputeAggressive},
        {"train_reset_stats", "Reset Stats", false}
    };

    const std::size_t rows = (specs.size() + 1) / 2;
    const float availableHeight = controlsHeight - controlsGap * std::max<std::size_t>(0, rows - 1);
    const float rowHeight = std::clamp(availableHeight / std::max<std::size_t>(1, rows), 16.f, 36.f);

    std::vector<TrainingControlButton> out;
    out.reserve(specs.size());
    for (std::size_t i = 0; i < specs.size(); ++i) {
        const std::size_t row = i / 2;
        const std::size_t col = i % 2;
        const float x = panel.left + controlsPad + static_cast<float>(col) * (colWidth + columnGap);
        const float y = controlsTop + static_cast<float>(row) * (rowHeight + controlsGap);
        out.push_back({
            sf::FloatRect{x, y, colWidth, rowHeight},
            specs[i].id,
            specs[i].label,
            specs[i].highlighted
        });
    }
    return out;
}

void drawTrainingControlButtons(sf::RenderWindow& window,
                                const sf::Font& font,
                                const std::vector<TrainingControlButton>& controls,
                                unsigned textSize) {
    sf::Text text;
    text.setFont(font);
    text.setCharacterSize(textSize);

    for (const auto& control : controls) {
        sf::RectangleShape button({control.bounds.width, control.bounds.height});
        button.setPosition(control.bounds.left, control.bounds.top);
        button.setFillColor(control.highlighted ? sf::Color(40, 92, 165, 165) : sf::Color(255, 255, 255, 16));
        button.setOutlineColor(control.highlighted ? sf::Color(208, 230, 255, 230) : sf::Color(160, 190, 235, 80));
        button.setOutlineThickness(control.highlighted ? 1.6f : 1.0f);
        window.draw(button);

        text.setFillColor(control.highlighted ? sf::Color(238, 247, 255) : sf::Color(212, 225, 248));
        text.setString(toSfString(control.label));
        const auto bounds = text.getLocalBounds();
        text.setPosition(control.bounds.left + 8.f,
                         control.bounds.top + (control.bounds.height - bounds.height) * 0.5f - bounds.top - 0.4f);
        window.draw(text);
    }
}

void drawTrainingScoreboardPanel(sf::RenderWindow& window,
                                 const sf::Font& font,
                                 const sf::FloatRect& panel,
                                 const TrainingScoreboard& board,
                                 ai::AgentKind whiteKind,
                                 ai::AgentKind blackKind,
                                 const TrainingUiState& ui,
                                 const std::vector<TrainingControlButton>& controls) {
    if (panel.width < 80.f || panel.height < 80.f) {
        return;
    }

    sf::RectangleShape box({panel.width, panel.height});
    box.setPosition(panel.left, panel.top);
    box.setFillColor(sf::Color(9, 13, 22, 190));
    box.setOutlineColor(sf::Color(178, 196, 232, 170));
    box.setOutlineThickness(1.4f);
    window.draw(box);

    const float sectionPad = std::max(8.f, panel.width * 0.05f);
    const float controlsHeight = std::clamp(panel.height * 0.43f, 200.f, panel.height - 140.f);
    const float splitGap = std::max(6.f, panel.height * 0.012f);
    const sf::FloatRect scoreArea{
        panel.left + sectionPad,
        panel.top + sectionPad,
        panel.width - 2.f * sectionPad,
        std::max(90.f, panel.height - controlsHeight - sectionPad * 2.f - splitGap)
    };
    const sf::FloatRect controlsArea{
        panel.left + sectionPad,
        scoreArea.top + scoreArea.height + splitGap,
        panel.width - 2.f * sectionPad,
        panel.top + panel.height - (scoreArea.top + scoreArea.height + splitGap) - sectionPad
    };

    const float padX = std::max(8.f, scoreArea.width * 0.04f);
    const float padY = std::max(6.f, scoreArea.height * 0.045f);
    const float lineStep = std::max(14.f, scoreArea.height * 0.10f);
    float y = scoreArea.top + padY;

    sf::Text text;
    text.setFont(font);
    text.setFillColor(sf::Color(232, 241, 255));

    text.setCharacterSize(static_cast<unsigned>(std::clamp(scoreArea.width * 0.070f, 13.f, 23.f)));
    text.setString(toSfString("Scoreboard IA"));
    text.setPosition(scoreArea.left + padX, y);
    window.draw(text);
    y += lineStep;

    text.setCharacterSize(static_cast<unsigned>(std::clamp(scoreArea.width * 0.046f, 10.f, 16.f)));
    text.setFillColor(sf::Color(200, 216, 242));
    text.setString(toSfString("Total " + std::to_string(board.totalMatches) +
                              " | Blanc " + std::to_string(board.whiteWins) +
                              " | Noir " + std::to_string(board.blackWins) +
                              " | Nuls " + std::to_string(board.draws)));
    text.setPosition(scoreArea.left + padX, y);
    window.draw(text);
    y += lineStep * 0.78f;

    const float rowHeight = std::max(17.f, scoreArea.height * 0.105f);
    const float colType = scoreArea.left + padX;
    const float colWin = scoreArea.left + scoreArea.width * 0.52f;
    const float colDraw = scoreArea.left + scoreArea.width * 0.62f;
    const float colLoss = scoreArea.left + scoreArea.width * 0.72f;
    const float colGames = scoreArea.left + scoreArea.width * 0.81f;
    const float colRoles = scoreArea.left + scoreArea.width * 0.90f;

    text.setCharacterSize(static_cast<unsigned>(std::clamp(scoreArea.width * 0.043f, 9.f, 14.f)));
    text.setFillColor(sf::Color(171, 194, 228));
    text.setString(toSfString("Type"));
    text.setPosition(colType, y);
    window.draw(text);
    text.setString(toSfString("V"));
    text.setPosition(colWin, y);
    window.draw(text);
    text.setString(toSfString("N"));
    text.setPosition(colDraw, y);
    window.draw(text);
    text.setString(toSfString("D"));
    text.setPosition(colLoss, y);
    window.draw(text);
    text.setString(toSfString("J"));
    text.setPosition(colGames, y);
    window.draw(text);
    text.setString(toSfString("B/N"));
    text.setPosition(colRoles, y);
    window.draw(text);

    y += rowHeight * 0.65f;
    const auto kinds = allAgentKinds();
    for (const auto kind : kinds) {
        const auto index = kindIndex(kind);
        const auto& stats = board.byType[index];
        const bool active = (kind == whiteKind || kind == blackKind);

        sf::RectangleShape rowBg({scoreArea.width - padX * 2.f, rowHeight * 0.88f});
        rowBg.setPosition(scoreArea.left + padX, y - rowHeight * 0.16f);
        rowBg.setFillColor(active ? sf::Color(48, 76, 125, 96) : sf::Color(255, 255, 255, 10));
        rowBg.setOutlineColor(sf::Color(180, 210, 255, active ? 120 : 35));
        rowBg.setOutlineThickness(active ? 1.1f : 0.7f);
        window.draw(rowBg);

        text.setCharacterSize(static_cast<unsigned>(std::clamp(scoreArea.width * 0.044f, 9.f, 15.f)));
        text.setFillColor(active ? sf::Color(238, 245, 255) : sf::Color(210, 224, 245));
        text.setString(toSfString(ai::agentKindLabel(kind)));
        text.setPosition(colType, y);
        window.draw(text);

        text.setString(toSfString(std::to_string(stats.wins)));
        text.setPosition(colWin, y);
        window.draw(text);
        text.setString(toSfString(std::to_string(stats.draws)));
        text.setPosition(colDraw, y);
        window.draw(text);
        text.setString(toSfString(std::to_string(stats.losses)));
        text.setPosition(colLoss, y);
        window.draw(text);
        text.setString(toSfString(std::to_string(typeGames(stats))));
        text.setPosition(colGames, y);
        window.draw(text);
        text.setString(toSfString(std::to_string(stats.asWhite) + "/" + std::to_string(stats.asBlack)));
        text.setPosition(colRoles, y);
        window.draw(text);

        y += rowHeight;
    }

    y += std::max(3.f, scoreArea.height * 0.014f);
    text.setCharacterSize(static_cast<unsigned>(std::clamp(scoreArea.width * 0.041f, 9.f, 14.f)));
    text.setFillColor(sf::Color(177, 197, 230));
    text.setString(toSfString("Points = resultat + noblesse + rythme - pertes"));
    text.setPosition(scoreArea.left + padX, y);
    window.draw(text);

    y += lineStep * 0.68f;
    std::string pointsLine = "Pts: ";
    for (const auto kind : kinds) {
        const auto& stats = board.byType[kindIndex(kind)];
        const long pts = std::lround(stats.pointsTotal);
        pointsLine += ai::agentKindLabel(kind) + "=" + std::to_string(pts) + " ";
    }
    text.setString(toSfString(clampText(pointsLine, 56)));
    text.setPosition(scoreArea.left + padX, y);
    window.draw(text);

    sf::RectangleShape controlsHeader({controlsArea.width, std::max(18.f, controlsArea.height * 0.12f)});
    controlsHeader.setPosition(controlsArea.left, controlsArea.top);
    controlsHeader.setFillColor(sf::Color(255, 255, 255, 14));
    controlsHeader.setOutlineColor(sf::Color(168, 196, 236, 55));
    controlsHeader.setOutlineThickness(0.9f);
    window.draw(controlsHeader);

    text.setCharacterSize(static_cast<unsigned>(std::clamp(panel.width * 0.042f, 10.f, 15.f)));
    text.setFillColor(sf::Color(206, 223, 250));
    text.setString(toSfString("Controle Training"));
    text.setPosition(controlsArea.left + 8.f, controlsArea.top + 2.f);
    window.draw(text);

    text.setCharacterSize(static_cast<unsigned>(std::clamp(panel.width * 0.036f, 9.f, 13.f)));
    text.setFillColor(sf::Color(170, 195, 234));
    text.setString(toSfString("Delay " + std::to_string(ui.delayMs) + "ms | Burst " +
                              std::to_string(ui.burstPly) + " | Turbo " +
                              std::string(ui.turboMode ? "ON" : "OFF")));
    text.setPosition(controlsArea.left + 8.f, controlsArea.top + controlsHeader.getSize().y - 2.f);
    window.draw(text);

    drawTrainingControlButtons(window, font, controls,
                               static_cast<unsigned>(std::clamp(panel.width * 0.036f, 9.f, 13.f)));
}

void syncBoardComputeAggressiveMode(ai::IAIPlayer& agent, bool enabled) {
    if (auto* boardCompute = dynamic_cast<ai::BoardComputeAgent*>(&agent)) {
        boardCompute->setAggressiveExploration(enabled);
    }
}

void syncTrainingAggressiveModes(ai::IAIPlayer& white, ai::IAIPlayer& black, bool enabled) {
    syncBoardComputeAggressiveMode(white, enabled);
    syncBoardComputeAggressiveMode(black, enabled);
}

bool trainingButtonHit(const std::vector<TrainingControlButton>& controls,
                       float x,
                       float y,
                       std::string& outId) {
    for (const auto& button : controls) {
        if (!button.bounds.contains({x, y})) {
            continue;
        }
        outId = button.id;
        return true;
    }
    return false;
}

/**
 * @brief Returns whether current user can interact on this side.
 */
bool canMoveNow(AppMode mode, chess::Side turn, chess::Side localSide) {
    if (mode == AppMode::Local) return true;
    if (mode == AppMode::VsAi) return turn == chess::Side::White;
    if (mode == AppMode::NetworkHost || mode == AppMode::NetworkJoin) return turn == localSide;
    return false;
}

/**
 * @brief Resolve game winner from final engine outcome.
 */
std::optional<chess::Side> winnerFromOutcome(const chess::Game& game) {
    if (game.outcome() == chess::Game::Outcome::WhiteWin) {
        return chess::Side::White;
    }
    if (game.outcome() == chess::Game::Outcome::BlackWin) {
        return chess::Side::Black;
    }
    return std::nullopt;
}

int countPawns(const chess::Board& board, chess::Side side) {
    int total = 0;
    for (const auto& row : board.grid()) {
        for (const auto& cell : row) {
            if (cell.has_value() && cell->side == side && cell->kind == chess::PieceKind::Pawn) {
                ++total;
            }
        }
    }
    return total;
}

int pieceNobility(chess::PieceKind kind) {
    switch (kind) {
        case chess::PieceKind::Pawn: return 1;
        case chess::PieceKind::Knight: return 3;
        case chess::PieceKind::Bishop: return 3;
        case chess::PieceKind::Rook: return 5;
        case chess::PieceKind::Queen: return 9;
        case chess::PieceKind::King: return 0;
    }
    return 0;
}

int boardNobility(const chess::Board& board, chess::Side side) {
    int total = 0;
    for (const auto& row : board.grid()) {
        for (const auto& cell : row) {
            if (cell.has_value() && cell->side == side) {
                total += pieceNobility(cell->kind);
            }
        }
    }
    return total;
}

std::string paceTierLabel(int plyCount) {
    if (plyCount < 250) return "extraordinaire";
    if (plyCount < 500) return "tres bien";
    if (plyCount < 750) return "bien";
    if (plyCount < 1000) return "correct";
    return "perfectible";
}

double paceBonus(int plyCount) {
    if (plyCount < 250) return 120.0;
    if (plyCount < 500) return 70.0;
    if (plyCount < 750) return 24.0;
    if (plyCount < 1000) return -25.0;
    return -95.0;
}

double winnerTempoBonus(bool won, int plyCount) {
    if (!won) {
        return 0.0;
    }
    if (plyCount < 250) return 460.0;
    if (plyCount < 500) return 280.0;
    if (plyCount < 750) return 140.0;
    if (plyCount < 1000) return 35.0;
    return -180.0;
}

double sideScore(std::optional<chess::Side> winner,
                 chess::Side side,
                 const chess::Board& finalBoard,
                 int plyCount) {
    const bool won = winner.has_value() && *winner == side;
    const bool lost = winner.has_value() && *winner != side;
    const auto opp = chess::opposite(side);

    double base = -120.0;
    if (won) {
        base = 1180.0;
    } else if (lost) {
        base = -1120.0;
    }

    const int materialLead = [&, opp]() {
        int own = 0;
        int enemy = 0;
        for (const auto& row : finalBoard.grid()) {
            for (const auto& cell : row) {
                if (!cell.has_value()) continue;
                const int val = pieceNobility(cell->kind) == 0 ? 0 : (pieceNobility(cell->kind) * 100);
                if (cell->side == side) own += val; else if (cell->side == opp) enemy += val;
            }
        }
        return own - enemy;
    }();
    const int nobilityLead = boardNobility(finalBoard, side) - boardNobility(finalBoard, opp);
    const int pawnLead = countPawns(finalBoard, side) - countPawns(finalBoard, opp);
    const double pieceAdvantage = 0.34 * static_cast<double>(materialLead) +
                                  17.0 * static_cast<double>(nobilityLead) +
                                  11.0 * static_cast<double>(pawnLead);
    const double tempo = paceBonus(plyCount) + winnerTempoBonus(won, plyCount);
    double drawPenalty = 0.0;
    if (!winner.has_value()) {
        drawPenalty = 90.0 + 0.18 * static_cast<double>(std::max(0, materialLead));
    }
    return base + pieceAdvantage + tempo - drawPenalty;
}

/**
 * @brief Convert a side into a readable color label.
 */
std::string sideToLabel(chess::Side side) {
    return side == chess::Side::White ? "blancs" : "noirs";
}

std::string modelPathForAgent(ai::AgentKind kind, chess::Side side) {
    const std::string sideKey = (side == chess::Side::White) ? "white" : "black";
    switch (kind) {
        case ai::AgentKind::QLearning:
        case ai::AgentKind::Hybrid:
            return std::string(kModelsDir) + "/qtable_" + sideKey + ".json";
        case ai::AgentKind::BoardCompute:
            return std::string(kModelsDir) + "/board_compute_" + sideKey + ".model";
        case ai::AgentKind::Random:
        case ai::AgentKind::Material:
            break;
    }
    return "";
}

void tryLoadAgentModel(ai::IAIPlayer& agent, ai::AgentKind kind, chess::Side side) {
    const std::string path = modelPathForAgent(kind, side);
    if (!path.empty()) {
        (void)agent.loadModel(path);
    }
}

void saveAgentModel(const ai::IAIPlayer& agent, ai::AgentKind kind, chess::Side side) {
    const std::string path = modelPathForAgent(kind, side);
    if (!path.empty()) {
        agent.saveModel(path);
    }
}

/**
 * @brief Perform exactly one legal AI move and record its transition.
 */
bool stepOneAIMove(chess::Game& game,
                   ai::IAIPlayer& white,
                   ai::IAIPlayer& black,
                   int& plyCounter) {
    if (game.isFinished()) {
        return false;
    }

    const auto side = game.turn();
    const auto moves = game.allLegalMoves(side);
    if (moves.empty()) {
        return false;
    }

    const auto selected = (side == chess::Side::White)
                              ? white.selectMove(game, moves, side)
                              : black.selectMove(game, moves, side);
    if (!selected.has_value()) {
        return false;
    }

    const auto before = game.board();
    if (!game.play(*selected)) {
        return false;
    }

    const auto after = game.board();
    if (side == chess::Side::White) {
        white.onOwnMovePlayed(before, *selected, after, side);
    } else {
        black.onOwnMovePlayed(before, *selected, after, side);
    }

    ++plyCounter;
    return true;
}

/**
 * @brief Finalize an episode and collect replay-like samples.
 */
void finalizeAiEpisode(chess::Game& game,
                       ai::IAIPlayer& white,
                       ai::IAIPlayer& black,
                       ai::AgentKind whiteKind,
                       ai::AgentKind blackKind,
                       TrainingScoreboard& scoreBoard,
                       std::vector<ai::Sample>& sampleOut,
                       int& matchCounter,
                       int& plyCounter,
                       int& globalGameId) {
    const auto winner = winnerFromOutcome(game);
    const auto finalBoard = game.board();
    white.onGameFinished(winner, plyCounter, finalBoard);
    black.onGameFinished(winner, plyCounter, finalBoard);

    const auto whiteSamples = white.drainEpisode();
    const auto blackSamples = black.drainEpisode();
    sampleOut.insert(sampleOut.end(), whiteSamples.begin(), whiteSamples.end());
    sampleOut.insert(sampleOut.end(), blackSamples.begin(), blackSamples.end());

    std::filesystem::create_directories(kTrainingDir);
    const std::string result = winner.has_value()
                                   ? (*winner == chess::Side::White ? "white_win" : "black_win")
                                   : "draw";
    const double whitePoints = sideScore(winner, chess::Side::White, finalBoard, plyCounter);
    const double blackPoints = sideScore(winner, chess::Side::Black, finalBoard, plyCounter);
    ai::EpisodeRecord record{
        globalGameId,
        plyCounter,
        result,
        countPawns(finalBoard, chess::Side::White),
        countPawns(finalBoard, chess::Side::Black),
        whitePoints,
        blackPoints,
        finalBoard.toStateKey(game.turn())
    };
    std::vector<ai::Sample> merged;
    merged.reserve(whiteSamples.size() + blackSamples.size());
    merged.insert(merged.end(), whiteSamples.begin(), whiteSamples.end());
    merged.insert(merged.end(), blackSamples.begin(), blackSamples.end());
    ai::appendEpisodeRecordJsonl(std::string(kTrainingDir) + "/episodes.jsonl", record);
    ai::appendSamplesJsonl(std::string(kTrainingDir) + "/transitions.jsonl", globalGameId, merged);
    ++globalGameId;

    registerMatchInScoreboard(scoreBoard, whiteKind, blackKind, whitePoints, blackPoints, winner);
    ++matchCounter;
    plyCounter = 0;
}

/**
 * @brief Run a training batch of AI vs AI games and persist outputs.
 */
void runTrainingBatch(chess::Game& game,
                     ai::IAIPlayer& white,
                     ai::IAIPlayer& black,
                     ai::AgentKind whiteKind,
                     ai::AgentKind blackKind,
                     TrainingScoreboard& scoreBoard,
                     int episodes,
                     int batchIndex,
                     std::vector<ai::Sample>& buffer,
                     std::string& summary,
                     int& globalGameId) {
    buffer.clear();

    int playedEpisodes = 0;
    for (int ep = 0; ep < episodes; ++ep) {
        game.reset();
        white.onEpisodeStart(chess::Side::White);
        black.onEpisodeStart(chess::Side::Black);

        int ply = 0;
        while (!game.isFinished() && ply < kTrainMaxPlyPerMatch) {
            if (!stepOneAIMove(game, white, black, ply)) {
                break;
            }
        }
        finalizeAiEpisode(game, white, black,
                          whiteKind, blackKind, scoreBoard,
                          buffer, playedEpisodes, ply, globalGameId);
    }

    std::filesystem::create_directories(kTrainingDir);
    std::filesystem::create_directories(kModelsDir);

    const std::string fileName = std::string(kTrainingDir) + "/training_batch_" + std::to_string(batchIndex) + ".json";
    ai::RingBuffer<ai::Sample> json;
    for (const auto& sample : buffer) {
        json.push(sample);
    }

    json.saveToFile(fileName, [](const ai::Sample& sample) {
        return std::string("  {\"state_before\":\"") + sample.stateBefore +
               "\",\"move\":\"" + sample.move +
               "\",\"state_after\":\"" + sample.stateAfter +
               "\",\"reward\":" + std::to_string(sample.reward) + "}";
    });

    saveAgentModel(white, whiteKind, chess::Side::White);
    saveAgentModel(black, blackKind, chess::Side::Black);

    summary = "Batch termine: " + std::to_string(playedEpisodes) + " parties, " +
              std::to_string(buffer.size()) + " transitions enregistrees." +
              " | limite match: " + std::to_string(kTrainMaxPlyPerMatch) + " demi-coups";
}

} // namespace

int main() {
    sf::RenderWindow window(sf::VideoMode(static_cast<unsigned int>(kWindowWidth),
                                         static_cast<unsigned int>(kWindowHeight)),
                            "NewChessMaster",
                            sf::Style::Titlebar | sf::Style::Close | sf::Style::Resize);
    window.setFramerateLimit(60);

    sf::Font font;
    const bool hasFont = loadUiFont(font);

    std::vector<Button> menu = buildMenu(font);

    chess::Game game;
    AppMode mode = AppMode::Menu;
    std::optional<chess::Vec2<int>> selected;
    std::vector<chess::Move> highlightedMoves;

    auto network = network::createDefaultSession();
    chess::Side localSide = chess::Side::White;

    ai::AgentKind vsAiKind = ai::AgentKind::BoardCompute;
    ai::AgentKind trainWhiteKind = ai::AgentKind::BoardCompute;
    ai::AgentKind trainBlackKind = ai::AgentKind::Hybrid;
    auto blackAi = ai::createAgent(vsAiKind, std::random_device{}());
    auto trainWhite = ai::createAgent(trainWhiteKind, std::random_device{}());
    auto trainBlack = ai::createAgent(trainBlackKind, std::random_device{}());
    tryLoadAgentModel(*blackAi, vsAiKind, chess::Side::Black);
    tryLoadAgentModel(*trainWhite, trainWhiteKind, chess::Side::White);
    tryLoadAgentModel(*trainBlack, trainBlackKind, chess::Side::Black);

    TrainingUiState trainingUi;
    bool requestBatchTraining = false;
    bool autoAIMatchRunning = false;
    int trainingMatchCount = 0;
    int trainingMoveInMatch = 0;
    sf::Clock autoMatchClock;

    int trainingBatchId = 0;
    int trainingGlobalGameId = 1;
    int lastAutoMergeAtTotalMatches = 0;
    int leagueGenerationId = 1;
    std::size_t cachedHistoryWhite = 0;
    std::size_t cachedHistoryBlack = 0;
    bool historyCacheInitialized = false;
    sf::Clock historyCacheClock;
    sf::Clock statusRefreshClock;
    std::vector<ai::Sample> trainingSamples;
    TrainingScoreboard trainingScoreboard;
    std::string trainingSummary = "Mode entrainement. Appuie sur T pour lancer.";
    std::string trainingResultLabel = "aucun";
    training::LeagueConfig leagueConfig;
    leagueConfig.maxPlyPerGame = kTrainMaxPlyPerMatch;
    leagueConfig.threadCount = std::max(1u, std::thread::hardware_concurrency());
    training::LeagueTrainer leagueTrainer{kModelsDir, kTrainingDir};

    MenuLayout menuLayout = computeMenuLayout(static_cast<float>(window.getSize().x),
                                              static_cast<float>(window.getSize().y));
    layoutMenuButtons(menu, menuLayout);
    GameLayout gameLayout = computeGameLayout(static_cast<float>(window.getSize().x),
                                              static_cast<float>(window.getSize().y),
                                              false);
    applyGameLayout(gameLayout);
    std::vector<TrainingControlButton> trainingControls;
    syncTrainingAggressiveModes(*trainWhite, *trainBlack, trainingUi.boardComputeAggressive);

    const auto startTrainingEpisode = [&]() {
        game.reset();
        syncTrainingAggressiveModes(*trainWhite, *trainBlack, trainingUi.boardComputeAggressive);
        trainWhite->onEpisodeStart(chess::Side::White);
        trainBlack->onEpisodeStart(chess::Side::Black);
        trainingMoveInMatch = 0;
        trainingResultLabel = "en cours";
        historyCacheInitialized = false;
    };

    const auto saveTrainingModels = [&]() {
        std::filesystem::create_directories(kModelsDir);
        saveAgentModel(*trainWhite, trainWhiteKind, chess::Side::White);
        saveAgentModel(*trainBlack, trainBlackKind, chess::Side::Black);
    };

    const auto runAutoMergeIfNeeded = [&]() {
        const int totalMatches = trainingScoreboard.totalMatches;
        if (totalMatches <= 0 || (totalMatches % kAutoMergeEveryMatches) != 0) {
            return;
        }
        if (lastAutoMergeAtTotalMatches == totalMatches) {
            return;
        }
        std::filesystem::create_directories(kModelsDir);
        const bool merged = ai::mergeBoardComputeNetworksWeightedCsv(
            std::string(kModelsDir) + "/board_compute_snapshots.csv",
            std::string(kModelsDir) + "/board_compute_merged_weighted.model");
        trainingResultLabel = merged
                                  ? "auto-merge top snapshots OK @" + std::to_string(totalMatches) + " parties"
                                  : "auto-merge top snapshots impossible";
        lastAutoMergeAtTotalMatches = totalMatches;
    };

    const auto updateTrainingStatus = [&]() {
        const std::string runningState = autoAIMatchRunning ? "ON" : "OFF";
        trainingUi.running = autoAIMatchRunning;
        const auto winner = winnerFromOutcome(game);
        std::string winnerLabel = "en cours";
        if (winner.has_value()) {
            winnerLabel = sideToLabel(*winner) + " gagnants";
        } else if (game.outcome() == chess::Game::Outcome::Draw) {
            winnerLabel = "match nul";
        } else if (game.isFinished()) {
            winnerLabel = "termine";
        }
        trainingSummary =
            "Mode entrainement IA: " + runningState +
            " | match #" + std::to_string(trainingMatchCount + 1) +
            " | coups: " + std::to_string(trainingMoveInMatch) +
            "/" + std::to_string(kTrainMaxPlyPerMatch) +
            " | delay: " + std::to_string(trainingUi.delayMs) + "ms" +
            " | anim: " + std::string(trainingUi.showAnimations ? "ON" : "OFF") +
            " | turbo: " + std::string(trainingUi.turboMode ? "ON" : "OFF") +
            " | burst: " + std::to_string(trainingUi.burstPly) +
            " | winner: " + winnerLabel +
            " | fin: " + trainingResultLabel +
            " | ai: " + ai::agentKindLabel(trainWhiteKind) + " vs " + ai::agentKindLabel(trainBlackKind) +
            " | total: " + std::to_string(trainingScoreboard.totalMatches) +
            " (B:" + std::to_string(trainingScoreboard.whiteWins) +
            " N:" + std::to_string(trainingScoreboard.blackWins) +
            " Nuls:" + std::to_string(trainingScoreboard.draws) + ")";
        const auto& whiteStats = trainingScoreboard.byType[kindIndex(trainWhiteKind)];
        const auto& blackStats = trainingScoreboard.byType[kindIndex(trainBlackKind)];
        trainingSummary += " | pts W/B: " +
                           std::to_string(std::lround(whiteStats.pointsTotal)) + " / " +
                           std::to_string(std::lround(blackStats.pointsTotal));
        const double epsW = ai::readableEpsilon(*trainWhite);
        const double epsB = ai::readableEpsilon(*trainBlack);
        if (epsW >= 0.0 && epsB >= 0.0) {
            trainingSummary += " | epsi: " + std::to_string(epsW) + " / " + std::to_string(epsB);
        }
        const auto* bcW = dynamic_cast<const ai::BoardComputeAgent*>(trainWhite.get());
        const auto* bcB = dynamic_cast<const ai::BoardComputeAgent*>(trainBlack.get());
        if (bcW != nullptr || bcB != nullptr) {
            const bool needRefresh = !historyCacheInitialized ||
                                     historyCacheClock.getElapsedTime().asMilliseconds() >= kTrainingHistoryRefreshMs;
            if (needRefresh) {
                cachedHistoryWhite = bcW != nullptr ? bcW->memoryEntryCount() : 0;
                cachedHistoryBlack = bcB != nullptr ? bcB->memoryEntryCount() : 0;
                historyCacheInitialized = true;
                historyCacheClock.restart();
            }
            trainingSummary += " | history: " + std::to_string(cachedHistoryWhite) +
                               " / " + std::to_string(cachedHistoryBlack);
        }
    };

    while (window.isOpen()) {
        const auto windowSize = window.getSize();
        const float windowW = static_cast<float>(windowSize.x);
        const float windowH = static_cast<float>(windowSize.y);
        menuLayout = computeMenuLayout(windowW, windowH);
        layoutMenuButtons(menu, menuLayout);
        gameLayout = computeGameLayout(windowW, windowH, mode == AppMode::Train);
        applyGameLayout(gameLayout);
        trainingControls = (mode == AppMode::Train)
                               ? buildTrainingControlButtons(gameLayout.trainingPanel, trainingUi, trainWhiteKind, trainBlackKind)
                               : std::vector<TrainingControlButton>{};

        sf::Event event{};
        while (window.pollEvent(event)) {
            if (event.type == sf::Event::Closed) {
                window.close();
            }

            if (event.type == sf::Event::Resized) {
                sf::View resizedView(sf::FloatRect(0.f, 0.f,
                                                  static_cast<float>(event.size.width),
                                                  static_cast<float>(event.size.height)));
                window.setView(resizedView);
            }

            if (event.type == sf::Event::KeyPressed && event.key.code == sf::Keyboard::Escape) {
                mode = AppMode::Menu;
                game.reset();
                autoAIMatchRunning = false;
                trainingMoveInMatch = 0;
                selected.reset();
                highlightedMoves.clear();
                network->close();
            }

            if (mode == AppMode::Train && event.type == sf::Event::KeyPressed) {
                if (event.key.code == sf::Keyboard::T) {
                    requestBatchTraining = true;
                    autoAIMatchRunning = false;
                    trainingResultLabel = "batch hors ligne";
                    continue;
                }

                if (event.key.code == sf::Keyboard::Return || event.key.code == sf::Keyboard::Enter ||
                    event.key.code == sf::Keyboard::Space) {
                    autoAIMatchRunning = !autoAIMatchRunning;
                    if (autoAIMatchRunning && game.isFinished()) {
                        startTrainingEpisode();
                    }
                    if (!autoAIMatchRunning) {
                        selected.reset();
                    }
                    trainingResultLabel = autoAIMatchRunning ? "en cours" : "pause";
                    autoMatchClock.restart();
                    updateTrainingStatus();
                    continue;
                }

                if (event.key.code == sf::Keyboard::R) {
                    startTrainingEpisode();
                    trainingMatchCount = 0;
                    trainingSamples.clear();
                    trainingScoreboard = TrainingScoreboard{};
                    lastAutoMergeAtTotalMatches = 0;
                    autoAIMatchRunning = false;
                    trainingResultLabel = "reset manuel";
                    updateTrainingStatus();
                    continue;
                }

                if (event.key.code == sf::Keyboard::A) {
                    trainingUi.showAnimations = !trainingUi.showAnimations;
                    if (!trainingUi.showAnimations) {
                        trainingUi.turboMode = true;
                    }
                    updateTrainingStatus();
                    continue;
                }
                if (event.key.code == sf::Keyboard::U) {
                    trainingUi.turboMode = !trainingUi.turboMode;
                    if (trainingUi.turboMode) {
                        trainingUi.showAnimations = false;
                    }
                    updateTrainingStatus();
                    continue;
                }
                if (event.key.code == sf::Keyboard::G) {
                    trainingUi.boardComputeAggressive = !trainingUi.boardComputeAggressive;
                    syncTrainingAggressiveModes(*trainWhite, *trainBlack, trainingUi.boardComputeAggressive);
                    updateTrainingStatus();
                    continue;
                }

                if (event.key.code == sf::Keyboard::Right) {
                    trainingUi.delayMs = std::min(1000, trainingUi.delayMs + 10);
                    updateTrainingStatus();
                    continue;
                }
                if (event.key.code == sf::Keyboard::Left) {
                    trainingUi.delayMs = std::max(0, trainingUi.delayMs - 10);
                    updateTrainingStatus();
                    continue;
                }
                if (event.key.code == sf::Keyboard::Up) {
                    trainingUi.burstPly = std::min(5000, trainingUi.burstPly + 32);
                    updateTrainingStatus();
                    continue;
                }
                if (event.key.code == sf::Keyboard::Down) {
                    trainingUi.burstPly = std::max(8, trainingUi.burstPly - 32);
                    updateTrainingStatus();
                    continue;
                }
                if (event.key.code == sf::Keyboard::W) {
                    trainWhiteKind = nextAgentKind(trainWhiteKind);
                    trainWhite = ai::createAgent(trainWhiteKind, std::random_device{}());
                    tryLoadAgentModel(*trainWhite, trainWhiteKind, chess::Side::White);
                    syncBoardComputeAggressiveMode(*trainWhite, trainingUi.boardComputeAggressive);
                    historyCacheInitialized = false;
                    startTrainingEpisode();
                    updateTrainingStatus();
                    continue;
                }
                if (event.key.code == sf::Keyboard::B) {
                    trainBlackKind = nextAgentKind(trainBlackKind);
                    trainBlack = ai::createAgent(trainBlackKind, std::random_device{}());
                    tryLoadAgentModel(*trainBlack, trainBlackKind, chess::Side::Black);
                    syncBoardComputeAggressiveMode(*trainBlack, trainingUi.boardComputeAggressive);
                    historyCacheInitialized = false;
                    startTrainingEpisode();
                    updateTrainingStatus();
                    continue;
                }
                if (event.key.code == sf::Keyboard::M) {
                    std::filesystem::create_directories(kModelsDir);
                    if (ai::mergeBoardComputeNetworksWeightedCsv(
                            std::string(kModelsDir) + "/board_compute_snapshots.csv",
                            std::string(kModelsDir) + "/board_compute_merged_weighted.model")) {
                        trainingResultLabel = "merge top reseaux ok (pires supprimes)";
                    } else {
                        trainingResultLabel = "merge reseaux impossible";
                    }
                    updateTrainingStatus();
                    continue;
                }
                if (event.key.code == sf::Keyboard::L) {
                    leagueConfig.maxPlyPerGame = kTrainMaxPlyPerMatch;
                    leagueConfig.population = {trainWhiteKind, trainBlackKind, ai::AgentKind::QLearning, ai::AgentKind::Material};
                    const auto leagueReport = leagueTrainer.runGeneration(leagueGenerationId++, leagueConfig);
                    trainingResultLabel = "league champion: " + leagueReport.championLabel +
                                          " | games: " + std::to_string(leagueReport.totalGames);
                    updateTrainingStatus();
                    continue;
                }
            }

            if (mode == AppMode::VsAi && event.type == sf::Event::KeyPressed) {
                if (event.key.code == sf::Keyboard::V) {
                    vsAiKind = nextAgentKind(vsAiKind);
                    blackAi = ai::createAgent(vsAiKind, std::random_device{}());
                    tryLoadAgentModel(*blackAi, vsAiKind, chess::Side::Black);
                    blackAi->onEpisodeStart(chess::Side::Black);
                }
            }

            bool pointerActivate = false;
            sf::Vector2f pointerPos{};
            if (event.type == sf::Event::MouseButtonReleased &&
                event.mouseButton.button == sf::Mouse::Left) {
                pointerPos = window.mapPixelToCoords({event.mouseButton.x, event.mouseButton.y});
                pointerActivate = true;
            } else if (event.type == sf::Event::TouchEnded) {
                pointerPos = window.mapPixelToCoords({event.touch.x, event.touch.y});
                pointerActivate = true;
            }

            if (!pointerActivate) {
                continue;
            }

            const float x = pointerPos.x;
            const float y = pointerPos.y;

            if (mode == AppMode::Menu) {
                for (const auto& b : menu) {
                    if (!b.bg.getGlobalBounds().contains({x, y})) {
                        continue;
                    }

                    game.reset();
                    selected.reset();
                    highlightedMoves.clear();
                    network->close();

                    if (b.id == "local") {
                        mode = AppMode::Local;
                    } else if (b.id == "vs_ai") {
                        mode = AppMode::VsAi;
                        blackAi->onEpisodeStart(chess::Side::Black);
                    } else if (b.id == "train") {
                        mode = AppMode::Train;
                        requestBatchTraining = false;
                        autoAIMatchRunning = false;
                        trainingMatchCount = 0;
                        trainingSamples.clear();
                        trainingScoreboard = TrainingScoreboard{};
                        lastAutoMergeAtTotalMatches = 0;
                        trainingMoveInMatch = 0;
                        trainingUi = TrainingUiState{};
                        syncTrainingAggressiveModes(*trainWhite, *trainBlack, trainingUi.boardComputeAggressive);
                        startTrainingEpisode();
                        updateTrainingStatus();
                    } else if (b.id == "host") {
                        mode = AppMode::NetworkHost;
                        localSide = chess::Side::White;
                        network->host(kPort);
                    } else if (b.id == "join") {
                        mode = AppMode::NetworkJoin;
                        localSide = chess::Side::Black;
                        network->connectTo("127.0.0.1", kPort);
                    }
                    break;
                }
                continue;
            }

            if (mode == AppMode::Train) {
                std::string controlId;
                if (trainingButtonHit(trainingControls,
                                      x,
                                      y,
                                      controlId)) {
                    if (controlId == "train_toggle_run") {
                        autoAIMatchRunning = !autoAIMatchRunning;
                        if (autoAIMatchRunning && game.isFinished()) {
                            startTrainingEpisode();
                        }
                        trainingResultLabel = autoAIMatchRunning ? "en cours" : "pause";
                        autoMatchClock.restart();
                    } else if (controlId == "train_reset_match") {
                        autoAIMatchRunning = false;
                        startTrainingEpisode();
                        trainingResultLabel = "match reset";
                    } else if (controlId == "train_toggle_anim") {
                        trainingUi.showAnimations = !trainingUi.showAnimations;
                        if (!trainingUi.showAnimations) {
                            trainingUi.turboMode = true;
                        }
                    } else if (controlId == "train_toggle_turbo") {
                        trainingUi.turboMode = !trainingUi.turboMode;
                        if (trainingUi.turboMode) {
                            trainingUi.showAnimations = false;
                        }
                    } else if (controlId == "train_delay_dec") {
                        trainingUi.delayMs = std::max(0, trainingUi.delayMs - 10);
                    } else if (controlId == "train_delay_inc") {
                        trainingUi.delayMs = std::min(1000, trainingUi.delayMs + 10);
                    } else if (controlId == "train_white_cycle") {
                        trainWhiteKind = nextAgentKind(trainWhiteKind);
                        trainWhite = ai::createAgent(trainWhiteKind, std::random_device{}());
                        tryLoadAgentModel(*trainWhite, trainWhiteKind, chess::Side::White);
                        syncBoardComputeAggressiveMode(*trainWhite, trainingUi.boardComputeAggressive);
                        startTrainingEpisode();
                    } else if (controlId == "train_black_cycle") {
                        trainBlackKind = nextAgentKind(trainBlackKind);
                        trainBlack = ai::createAgent(trainBlackKind, std::random_device{}());
                        tryLoadAgentModel(*trainBlack, trainBlackKind, chess::Side::Black);
                        syncBoardComputeAggressiveMode(*trainBlack, trainingUi.boardComputeAggressive);
                        startTrainingEpisode();
                    } else if (controlId == "train_burst_dec") {
                        trainingUi.burstPly = std::max(8, trainingUi.burstPly - 32);
                    } else if (controlId == "train_burst_inc") {
                        trainingUi.burstPly = std::min(5000, trainingUi.burstPly + 32);
                    } else if (controlId == "train_batch") {
                        requestBatchTraining = true;
                        autoAIMatchRunning = false;
                        trainingResultLabel = "batch hors ligne";
                    } else if (controlId == "train_merge") {
                        std::filesystem::create_directories(kModelsDir);
                        if (ai::mergeBoardComputeNetworksWeightedCsv(
                                std::string(kModelsDir) + "/board_compute_snapshots.csv",
                                std::string(kModelsDir) + "/board_compute_merged_weighted.model")) {
                            trainingResultLabel = "merge top reseaux ok (pires supprimes)";
                        } else {
                            trainingResultLabel = "merge reseaux impossible";
                        }
                    } else if (controlId == "train_league") {
                        leagueConfig.maxPlyPerGame = kTrainMaxPlyPerMatch;
                        leagueConfig.population = {
                            trainWhiteKind, trainBlackKind, ai::AgentKind::QLearning, ai::AgentKind::Material
                        };
                        const auto leagueReport = leagueTrainer.runGeneration(leagueGenerationId++, leagueConfig);
                        trainingResultLabel = "league champion: " + leagueReport.championLabel +
                                              " | games: " + std::to_string(leagueReport.totalGames);
                    } else if (controlId == "train_toggle_audacity") {
                        trainingUi.boardComputeAggressive = !trainingUi.boardComputeAggressive;
                        syncTrainingAggressiveModes(*trainWhite, *trainBlack, trainingUi.boardComputeAggressive);
                    } else if (controlId == "train_reset_stats") {
                        trainingMatchCount = 0;
                        trainingSamples.clear();
                        trainingScoreboard = TrainingScoreboard{};
                        lastAutoMergeAtTotalMatches = 0;
                        trainingResultLabel = "stats reset";
                    }
                    updateTrainingStatus();
                }
                continue;
            }

            if (game.isFinished()) {
                continue;
            }

            const auto clicked = boardCoordinate(
                static_cast<int>(std::lround(x)),
                static_cast<int>(std::lround(y))
            );
            if (!clicked.has_value()) {
                continue;
            }

            if (!canMoveNow(mode, game.turn(), localSide)) {
                continue;
            }

            if (!selected.has_value()) {
                const auto piece = game.board().pieceAt(*clicked);
                if (!piece.has_value() || piece->side != game.turn()) {
                    continue;
                }
                selected = clicked;
                highlightedMoves = game.legalMovesFrom(*clicked);
                continue;
            }

            const chess::Move move{*selected, *clicked};
            selected.reset();
            highlightedMoves.clear();

            if (!game.isLegalMove(move)) {
                continue;
            }

            const auto before = game.board();
            game.play(move);
            const auto after = game.board();

            if (mode == AppMode::NetworkHost || mode == AppMode::NetworkJoin) {
                network->sendMove(move);
                (void)before;
                (void)after;
            }
        }

        // AI move for Local vs AI mode.
        if (mode == AppMode::VsAi && !game.isFinished() && game.turn() == chess::Side::Black) {
            const auto moves = game.allLegalMoves(chess::Side::Black);
            const auto selected = blackAi->selectMove(game, moves, chess::Side::Black);
            if (selected.has_value()) {
                const auto before = game.board();
                if (game.play(*selected)) {
                    const auto after = game.board();
                    blackAi->onOwnMovePlayed(before, *selected, after, chess::Side::Black);
                }
            }
        }

        // Auto-play loop for AI vs AI training.
        if (mode == AppMode::Train && autoAIMatchRunning) {
            const auto finalizeAndRestart = [&](const std::string& label) {
                trainingResultLabel = label + " | rythme: " + paceTierLabel(trainingMoveInMatch);
                finalizeAiEpisode(game, *trainWhite, *trainBlack,
                                  trainWhiteKind, trainBlackKind, trainingScoreboard,
                                  trainingSamples, trainingMatchCount, trainingMoveInMatch, trainingGlobalGameId);
                if (trainingMatchCount % kAutosaveEveryMatches == 0) {
                    saveTrainingModels();
                }
                startTrainingEpisode();
                runAutoMergeIfNeeded();
            };

            const auto processSingleStep = [&]() -> bool {
                if (game.isFinished()) {
                    const auto winner = winnerFromOutcome(game);
                    if (winner.has_value()) {
                        finalizeAndRestart("victoire " + sideToLabel(*winner));
                    } else {
                        finalizeAndRestart("match nul");
                    }
                    return true;
                }
                if (!stepOneAIMove(game, *trainWhite, *trainBlack, trainingMoveInMatch)) {
                    finalizeAndRestart("termine (aucun coup legal)");
                    return true;
                }
                if (trainingMoveInMatch >= kTrainMaxPlyPerMatch) {
                    finalizeAndRestart("nulle technique (limite coups)");
                    return true;
                }
                return false;
            };

            const bool fastMode = trainingUi.turboMode || !trainingUi.showAnimations;
            if (fastMode) {
                const int burst = std::max(1, trainingUi.burstPly);
                sf::Clock turboSliceClock;
                bool immediateStatus = false;
                for (int i = 0; i < burst && autoAIMatchRunning; ++i) {
                    immediateStatus = processSingleStep() || immediateStatus;
                    if (turboSliceClock.getElapsedTime().asMilliseconds() >= kTrainTurboFrameBudgetMs) {
                        break;
                    }
                }
                if (immediateStatus ||
                    statusRefreshClock.getElapsedTime().asMilliseconds() >= kTrainingStatusRefreshMs) {
                    updateTrainingStatus();
                    statusRefreshClock.restart();
                }
            } else if (autoMatchClock.getElapsedTime().asMilliseconds() >= trainingUi.delayMs) {
                const bool finished = processSingleStep();
                if (!finished) {
                    autoMatchClock.restart();
                }
                updateTrainingStatus();
                statusRefreshClock.restart();
            }
        }

        // Network turn: receive remote move when it is opponent side.
        if ((mode == AppMode::NetworkHost || mode == AppMode::NetworkJoin) &&
            network->isConnected() && !game.isFinished() && game.turn() != localSide) {
            chess::Move remoteMove;
            if (network->receiveMove(remoteMove)) {
                game.play(remoteMove);
            }
        }

        // Start training batch when requested (offline dump).
        if (mode == AppMode::Train && requestBatchTraining) {
            requestBatchTraining = false;
            ++trainingBatchId;
            runTrainingBatch(game, *trainWhite, *trainBlack,
                            trainWhiteKind, trainBlackKind, trainingScoreboard,
                            trainingUi.batchSize, trainingBatchId,
                            trainingSamples, trainingSummary, trainingGlobalGameId);
            runAutoMergeIfNeeded();
            if (trainingResultLabel.find("auto-merge") != std::string::npos) {
                trainingSummary += " | " + trainingResultLabel;
            }
            const double epsW = ai::readableEpsilon(*trainWhite);
            const double epsB = ai::readableEpsilon(*trainBlack);
            if (epsW >= 0.0 && epsB >= 0.0) {
                trainingSummary += " | epsilon blanc: " + std::to_string(epsW) +
                                   " | epsilon noir: " + std::to_string(epsB);
            }
        }

        window.clear(sf::Color(20, 20, 24));

        if (mode == AppMode::Menu) {
            drawBackground(window);
            drawHorizon(window);

            sf::RectangleShape panel({menuLayout.panel.width, menuLayout.panel.height});
            panel.setPosition(menuLayout.panel.left, menuLayout.panel.top);
            panel.setFillColor(sf::Color(8, 11, 20, 185));
            panel.setOutlineColor(sf::Color(180, 196, 230, 180));
            panel.setOutlineThickness(1.6f);
            window.draw(panel);

            if (hasFont) {
                sf::Text title;
                title.setFont(font);
                title.setCharacterSize(menuLayout.titleSize);
                title.setFillColor(sf::Color(240, 245, 255));
                title.setPosition(menuLayout.titlePos);
                title.setString(toSfString("NewChessMaster - IA League Lab"));
                window.draw(title);

                sf::Text subtitle;
                subtitle.setFont(font);
                subtitle.setCharacterSize(menuLayout.subtitleSize);
                subtitle.setFillColor(sf::Color(184, 201, 232));
                subtitle.setPosition(menuLayout.subtitlePos);
                subtitle.setString(toSfString("Architecture modulaire | entrainement evolutif | analyse live"));
                window.draw(subtitle);
            }

            for (const auto& b : menu) {
                window.draw(b.bg);
                window.draw(b.label);
            }

            if (hasFont) {
                sf::Text footer;
                footer.setFont(font);
                footer.setCharacterSize(menuLayout.footerSize);
                footer.setFillColor(sf::Color(195, 210, 236));
                footer.setPosition(menuLayout.footerPos);
                footer.setString(toSfString("ESC: retour menu | Mode Train: W/B type IA, M merge, L league"));
                window.draw(footer);
            }
        } else {
            drawBackground(window);
            drawHorizon(window);
            const bool headlessTrainingView = (mode == AppMode::Train) &&
                                              (trainingUi.turboMode || !trainingUi.showAnimations);
            if (!headlessTrainingView) {
                for (int row = 0; row < kBoardSide; ++row) {
                    for (int col = 0; col < kBoardSide; ++col) {
                        drawIsoTile(window, row, col, (row + col) % 2 == 0);
                    }
                }

                if (selected.has_value()) {
                    drawTileOverlay(window, *selected, sf::Color(84, 150, 255, 75));

                    for (const auto& move : highlightedMoves) {
                        sf::CircleShape dot(10.f);
                        dot.setFillColor(sf::Color(60, 220, 110, 170));
                        dot.setOrigin(10.f, 10.f);
                        const auto targetCenter = squareCenter(move.to);
                        const float targetScale = tileScale(move.to);
                        dot.setScale(targetScale, targetScale);
                        dot.setPosition(targetCenter.x, targetCenter.y);
                        window.draw(dot);
                    }
                }

                for (int depth = 0; depth < (kBoardSide * 2 - 1); ++depth) {
                    for (int row = 0; row < kBoardSide; ++row) {
                        const int col = depth - row;
                        if (col < 0 || col >= kBoardSide) {
                            continue;
                        }

                        const auto piece = game.board().pieceAt({row, col});
                        if (piece.has_value()) {
                            drawPiece(window, {row, col}, *piece);
                        }
                    }
                }
            } else {
                sf::RectangleShape fastOverlay({gameLayout.boardSize, gameLayout.boardSize});
                fastOverlay.setPosition(gameLayout.boardLeft, gameLayout.boardTop);
                fastOverlay.setFillColor(sf::Color(7, 12, 20, 195));
                fastOverlay.setOutlineColor(sf::Color(120, 190, 255, 105));
                fastOverlay.setOutlineThickness(1.4f);
                window.draw(fastOverlay);

                if (hasFont) {
                    sf::Text fastText;
                    fastText.setFont(font);
                    fastText.setCharacterSize(static_cast<unsigned>(
                        std::clamp(gameLayout.boardSize * 0.045f, 16.f, 30.f)));
                    fastText.setFillColor(sf::Color(214, 232, 255));
                    fastText.setString(toSfString("Turbo Headless"));
                    const auto bounds = fastText.getLocalBounds();
                    fastText.setPosition(gameLayout.boardLeft + (gameLayout.boardSize - bounds.width) * 0.5f,
                                         gameLayout.boardTop + gameLayout.boardSize * 0.42f - bounds.height);
                    window.draw(fastText);
                }
            }

            if (hasFont) {
                if (mode == AppMode::Train) {
                    drawTrainingScoreboardPanel(window, font, gameLayout.trainingPanel, trainingScoreboard,
                                                trainWhiteKind, trainBlackKind,
                                                trainingUi, trainingControls);
                }

                sf::Text status;
                status.setFont(font);
                status.setCharacterSize(static_cast<unsigned>(std::clamp(gameLayout.windowWidth * 0.017f, 12.f, 20.f)));
                status.setFillColor(sf::Color::White);
                status.setPosition(gameLayout.margin, gInfoY + 2.f);

                if (mode == AppMode::Train) {
                    const auto maxChars = static_cast<std::size_t>(std::max(48.f, gameLayout.windowWidth / 8.4f));
                    status.setString(toSfString(clampText(trainingSummary, maxChars)));
                } else {
                    status.setString(toSfString(game.statusText()));
                }
                window.draw(status);

                if (mode == AppMode::Train || mode == AppMode::VsAi ||
                    mode == AppMode::NetworkHost || mode == AppMode::NetworkJoin) {
                    std::string helper;
                    if (mode == AppMode::Train) {
                        helper = "Boutons a droite: run, turbo, merge, league | Clavier: Entree/space run, T batch x" +
                                 std::to_string(trainingUi.batchSize) +
                                 ", R reset, A anim, U turbo, G audace, W/B IA, <-/-> delay, ^/v burst | auto-merge/" +
                                 std::to_string(kAutoMergeEveryMatches);
                    } else if (mode == AppMode::VsAi) {
                        helper = "Vs IA: V change type IA noire (" + ai::agentKindLabel(vsAiKind) + ")";
                    } else {
                        helper = std::string("R\u00e9seau: ") + (network->isConnected() ? "connect\u00e9" : "en attente");
                    }

                    sf::Text sub;
                    sub.setFont(font);
                    sub.setCharacterSize(static_cast<unsigned>(std::clamp(gameLayout.windowWidth * 0.014f, 10.f, 16.f)));
                    sub.setFillColor(sf::Color(200, 200, 220));
                    sub.setPosition(gameLayout.margin, gInfoY + 30.f);
                    const auto maxChars = static_cast<std::size_t>(std::max(40.f, gameLayout.windowWidth / 8.0f));
                    sub.setString(toSfString(clampText(helper, maxChars)));
                    window.draw(sub);
                }
            }
        }

        window.display();
    }

    return 0;
}
