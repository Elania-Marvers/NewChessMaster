#include <SFML/Graphics.hpp>

#include <array>
#include <memory>
#include <optional>
#include <random>
#include <cmath>
#include <string_view>
#include <string>
#include <vector>
#include <algorithm>

#include "ai_system.hpp"
#include "chess.hpp"
#include "network_match.hpp"

namespace {

constexpr int kWindowWidth = 940;
constexpr int kWindowHeight = 860;
constexpr int kBoardSide = 8;
// Top-down projection tuned for training visibility (Apple-like board readout).
constexpr bool kTopDownView = true;
constexpr float kBoardOriginX = 174.f;
constexpr float kBoardOriginY = 138.f;
constexpr float kCellDx = 74.f;
constexpr float kCellDy = 74.f;
constexpr float kPerspective = 0.0f;
constexpr float kDepthLift = 0.f;
constexpr float kDepthSkew = 0.f;
constexpr float kBoardHeight = 1.0f;
constexpr float kFloorHeight = 58.f;
constexpr float kHorizonY = 156.f;
constexpr float kHorizonLength = 860.f;
constexpr float kHorizonOffset = 40.f;
constexpr float kInfoY = 742.f;
constexpr int kPort = 5555;
constexpr int kTrainingBatchSize = 3;
constexpr int kTrainAutoDelayMs = 450;
constexpr int kTrainPostMatchPauseMs = 900;

// AppMode controls allowed actions and HUD/flow.
enum class AppMode { Menu, Local, VsAi, NetworkHost, NetworkJoin, Train };

struct Button {
    sf::RectangleShape bg;
    sf::Text label;
    std::string id;
};

sf::Color tileLight() { return sf::Color(236, 218, 185); }
sf::Color tileDark() { return sf::Color(126, 88, 52); }

sf::Color pieceFill(chess::Side side) {
    return side == chess::Side::White ? sf::Color(252, 251, 244) : sf::Color(28, 28, 33);
}

sf::Color pieceStroke(chess::Side side) {
    return side == chess::Side::White ? sf::Color(80, 80, 92) : sf::Color(225, 225, 230);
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
        return {kBoardOriginX + col * kCellDx, kBoardOriginY + row * kCellDy};
    }

    const auto depth = tileDepth(row, col);
    const float perspective = 1.f - kPerspective * depth;
    const float stretch = 1.f + kDepthSkew * depth * 0.06f;

    const float x = kBoardOriginX + (col - row) * kCellDx * perspective * stretch;
    const float y = kHorizonY + (row + col) * kCellDy * perspective + kDepthLift * depth;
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
    sf::RectangleShape line(sf::Vector2f{kHorizonLength, 2.4f});
    line.setPosition(kBoardOriginX - kHorizonLength / 2.f + kHorizonOffset, kHorizonY - 2.f);
    line.setRotation(-2.f);
    line.setFillColor(sf::Color(255, 255, 255, 74));
    window.draw(line);

    for (int i = 0; i < 10; ++i) {
        sf::RectangleShape rail(sf::Vector2f{10.f, 1.6f});
        rail.setOrigin(0.f, 0.8f);
        rail.setFillColor(sf::Color(255, 255, 255, static_cast<sf::Uint8>(20 + 2 * i)));
        const float t = i / 9.f;
        rail.setPosition(
            kBoardOriginX - kHorizonLength / 2.f + kHorizonOffset + t * kHorizonLength,
            kHorizonY - 6.f + std::sin(t * 3.141592f) * 3.f
        );
        window.draw(rail);
    }
}

void drawBackground(sf::RenderWindow& window) {
    sf::VertexArray sky(sf::TriangleStrip, 4);
    sky[0] = sf::Vertex({0.f, 0.f}, sf::Color(12, 14, 20));
    sky[1] = sf::Vertex({static_cast<float>(kWindowWidth), 0.f}, sf::Color(15, 18, 30));
    sky[2] = sf::Vertex({0.f, kBoardOriginY}, sf::Color(24, 27, 38));
    sky[3] = sf::Vertex({static_cast<float>(kWindowWidth), kBoardOriginY}, sf::Color(24, 27, 38));
    window.draw(sky);

    sf::VertexArray floor(sf::TriangleStrip, 4);
    floor[0] = sf::Vertex({0.f, kBoardOriginY}, sf::Color(40, 43, 56));
    floor[1] = sf::Vertex({static_cast<float>(kWindowWidth), kBoardOriginY}, sf::Color(42, 42, 54));
    floor[2] = sf::Vertex({0.f, static_cast<float>(kWindowHeight)}, sf::Color(22, 22, 27));
    floor[3] = sf::Vertex({static_cast<float>(kWindowWidth), static_cast<float>(kWindowHeight)}, sf::Color(14, 14, 18));
    window.draw(floor);

    sf::RectangleShape strip(sf::Vector2f(static_cast<float>(kWindowWidth), kFloorHeight));
    strip.setPosition(0.f, kBoardOriginY + 260.f);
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

    if (bestDist < 3600.f) {
        return best;
    }
    return std::nullopt;
}

/**
 * @brief Build menu controls.
 */
std::vector<Button> buildMenu(sf::Font& font) {
    const std::array<std::string, 5> labels = {
        "1. Local 2 joueurs",
        "2. Local vs IA",
        "3. Entra\u00eener IAs",
        "4. R\u00e9seau h\u00f4te",
        "5. R\u00e9seau rejoindre"
    };

    const std::array<std::string, 5> ids = {"local", "vs_ai", "train", "host", "join"};

    std::vector<Button> buttons;
    for (int i = 0; i < 5; ++i) {
        Button b;
        b.id = ids[i];
        b.bg.setPosition(30.f, 18.f + i * 64.f);
        b.bg.setSize({static_cast<float>(kWindowWidth - 60), 46.f});
        b.bg.setFillColor(sf::Color(26, 26, 33));
        b.bg.setOutlineColor(sf::Color::White);
        b.bg.setOutlineThickness(1.2f);

        b.label.setFont(font);
        b.label.setCharacterSize(19);
        b.label.setFillColor(sf::Color::White);
        b.label.setString(toSfString(labels[i]));
        b.label.setPosition(52.f, 30.f + i * 64.f);

        buttons.push_back(std::move(b));
    }
    return buttons;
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

/**
 * @brief Convert a side into a readable color label.
 */
std::string sideToLabel(chess::Side side) {
    return side == chess::Side::White ? "blancs" : "noirs";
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
                       std::vector<ai::Sample>& sampleOut,
                       int& matchCounter,
                       int& plyCounter) {
    const auto winner = winnerFromOutcome(game);
    white.onGameFinished(winner, plyCounter);
    black.onGameFinished(winner, plyCounter);

    const auto whiteSamples = white.drainEpisode();
    const auto blackSamples = black.drainEpisode();
    sampleOut.insert(sampleOut.end(), whiteSamples.begin(), whiteSamples.end());
    sampleOut.insert(sampleOut.end(), blackSamples.begin(), blackSamples.end());

    ++matchCounter;
    plyCounter = 0;
}

/**
 * @brief Run a training batch of AI vs AI games and persist outputs.
 */
void runTrainingBatch(chess::Game& game,
                     ai::QLearningAgent& white,
                     ai::QLearningAgent& black,
                     int episodes,
                     int batchIndex,
                     std::vector<ai::Sample>& buffer,
                     std::string& summary) {
    buffer.clear();

    int playedEpisodes = 0;
    for (int ep = 0; ep < episodes; ++ep) {
        game.reset();
        white.onEpisodeStart(chess::Side::White);
        black.onEpisodeStart(chess::Side::Black);

        int ply = 0;
        while (!game.isFinished() && ply < 2000) {
            if (!stepOneAIMove(game, white, black, ply)) {
                break;
            }
        }
        finalizeAiEpisode(game, white, black, buffer, playedEpisodes, ply);
    }

    const std::string fileName = "training_batch_" + std::to_string(batchIndex) + ".json";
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

    white.saveModel("qtable_white.json");
    black.saveModel("qtable_black.json");

    summary = "Batch termin\u00e9: " + std::to_string(playedEpisodes) + " parties, " +
              std::to_string(buffer.size()) + " transitions enregistr\u00e9es.";
}

} // namespace

int main() {
    sf::RenderWindow window(sf::VideoMode(static_cast<unsigned int>(kWindowWidth),
                                         static_cast<unsigned int>(kWindowHeight)),
                            "NewChessMaster");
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

    auto blackAi = std::make_unique<ai::MaterialAgent>(std::random_device{}());
    ai::QLearningAgent trainWhite(std::random_device{}());
    ai::QLearningAgent trainBlack(std::random_device{}());

    bool requestBatchTraining = false;
    bool autoAIMatchRunning = false;
    bool waitingForNextMatch = false;
    int trainingMatchCount = 0;
    int trainingMoveInMatch = 0;
    int trainingMoveDelayMs = kTrainAutoDelayMs;
    sf::Clock autoMatchClock;
    sf::Clock postMatchClock;

    int trainingBatchId = 0;
    std::vector<ai::Sample> trainingSamples;
    std::string trainingSummary = "Mode entra\u00eenement. Appuie sur T pour lancer.";

    const auto startTrainingEpisode = [&]() {
        game.reset();
        trainWhite.onEpisodeStart(chess::Side::White);
        trainBlack.onEpisodeStart(chess::Side::Black);
        trainingMoveInMatch = 0;
    };

    const auto updateTrainingStatus = [&]() {
        const std::string runningState = autoAIMatchRunning ? "ON" : "OFF";
        const auto winner = winnerFromOutcome(game);
        std::string winnerLabel = "en cours";
        if (winner.has_value()) {
            winnerLabel = sideToLabel(*winner) + " gagnants";
        } else if (game.outcome() == chess::Game::Outcome::Draw) {
            winnerLabel = "match nul";
        }
        trainingSummary =
            "Mode entrainement IA: " + runningState +
            " | match #" + std::to_string(trainingMatchCount + 1) +
            " | coups: " + std::to_string(trainingMoveInMatch) +
            " | delay: " + std::to_string(trainingMoveDelayMs) + "ms" +
            " | winner: " + winnerLabel +
            " | epsi: " + std::to_string(trainWhite.epsilon()) + " / " +
            std::to_string(trainBlack.epsilon());
    };

    while (window.isOpen()) {
        sf::Event event{};
        while (window.pollEvent(event)) {
            if (event.type == sf::Event::Closed) {
                window.close();
            }

            if (event.type == sf::Event::KeyPressed && event.key.code == sf::Keyboard::Escape) {
                mode = AppMode::Menu;
                game.reset();
                autoAIMatchRunning = false;
                waitingForNextMatch = false;
                trainingMoveInMatch = 0;
                selected.reset();
                highlightedMoves.clear();
                network->close();
            }

            if (mode == AppMode::Train && event.type == sf::Event::KeyPressed) {
                if (event.key.code == sf::Keyboard::T) {
                    requestBatchTraining = true;
                    autoAIMatchRunning = false;
                    waitingForNextMatch = false;
                    continue;
                }

                if (event.key.code == sf::Keyboard::Return || event.key.code == sf::Keyboard::Enter ||
                    event.key.code == sf::Keyboard::Space) {
                    autoAIMatchRunning = !autoAIMatchRunning;
                    waitingForNextMatch = false;
                    if (autoAIMatchRunning && game.isFinished()) {
                        startTrainingEpisode();
                    }
                    if (!autoAIMatchRunning) {
                        selected.reset();
                    }
                    autoMatchClock.restart();
                    updateTrainingStatus();
                    continue;
                }

                if (event.key.code == sf::Keyboard::R) {
                    startTrainingEpisode();
                    trainingMatchCount = 0;
                    trainingSamples.clear();
                    autoAIMatchRunning = false;
                    waitingForNextMatch = false;
                    updateTrainingStatus();
                    continue;
                }

                if (event.key.code == sf::Keyboard::Right) {
                    trainingMoveDelayMs = std::min(5000, trainingMoveDelayMs + 50);
                    updateTrainingStatus();
                    continue;
                }
                if (event.key.code == sf::Keyboard::Left) {
                    trainingMoveDelayMs = std::max(50, trainingMoveDelayMs - 50);
                    updateTrainingStatus();
                    continue;
                }
            }

            if (event.type != sf::Event::MouseButtonPressed || event.mouseButton.button != sf::Mouse::Left) {
                continue;
            }

            const int x = event.mouseButton.x;
            const int y = event.mouseButton.y;

            if (mode == AppMode::Menu) {
                for (const auto& b : menu) {
                    if (!b.bg.getGlobalBounds().contains({static_cast<float>(x), static_cast<float>(y)})) {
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
                        waitingForNextMatch = false;
                        trainingMatchCount = 0;
                        trainingSamples.clear();
                        trainingMoveInMatch = 0;
                        trainingMoveDelayMs = kTrainAutoDelayMs;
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

            if (mode == AppMode::Train || game.isFinished()) {
                continue;
            }

            const auto clicked = boardCoordinate(x, y);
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

        // Auto-play loop for AI vs AI training (spectacle).
        if (mode == AppMode::Train && autoAIMatchRunning) {
            if (game.isFinished()) {
                if (!waitingForNextMatch) {
                    finalizeAiEpisode(game, trainWhite, trainBlack,
                                     trainingSamples, trainingMatchCount, trainingMoveInMatch);
                    waitingForNextMatch = true;
                    postMatchClock.restart();
                    updateTrainingStatus();
                } else if (postMatchClock.getElapsedTime().asMilliseconds() >= kTrainPostMatchPauseMs) {
                    startTrainingEpisode();
                    waitingForNextMatch = false;
                    updateTrainingStatus();
                    autoMatchClock.restart();
                }
            } else if (autoMatchClock.getElapsedTime().asMilliseconds() >= trainingMoveDelayMs) {
                if (!stepOneAIMove(game, trainWhite, trainBlack, trainingMoveInMatch)) {
                    finalizeAiEpisode(game, trainWhite, trainBlack,
                                     trainingSamples, trainingMatchCount, trainingMoveInMatch);
                    waitingForNextMatch = true;
                    postMatchClock.restart();
                    updateTrainingStatus();
                } else {
                    autoMatchClock.restart();
                }
                updateTrainingStatus();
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
            runTrainingBatch(game, trainWhite, trainBlack, kTrainingBatchSize,
                            trainingBatchId, trainingSamples, trainingSummary);
            trainingSummary += " | epsilon blanc: " +
                               std::to_string(trainWhite.epsilon()) +
                               " | epsilon noir: " +
                               std::to_string(trainBlack.epsilon());
        }

        window.clear(sf::Color(20, 20, 24));

        if (mode == AppMode::Menu) {
            for (const auto& b : menu) {
                window.draw(b.bg);
                window.draw(b.label);
            }
        } else {
            drawBackground(window);
            drawHorizon(window);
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

            if (hasFont) {
                sf::Text status;
                status.setFont(font);
                status.setCharacterSize(16);
                status.setFillColor(sf::Color::White);
                status.setPosition(12.f, kInfoY + 2.f);

                if (mode == AppMode::Train) {
                    status.setString(toSfString(trainingSummary));
                } else {
                    status.setString(toSfString(game.statusText()));
                }
                window.draw(status);

                if (mode == AppMode::Train || mode == AppMode::NetworkHost || mode == AppMode::NetworkJoin) {
                    std::string helper;
                    if (mode == AppMode::Train) {
                        helper = "Entr\u00e9e/space: d\u00e9marrer/arr\u00eater boucle IA vs IA | T: batch x" +
                                 std::to_string(kTrainingBatchSize) +
                                 " | R: reset match | \u2190/\u2192: vitesse";
                    } else {
                        helper = std::string("R\u00e9seau: ") + (network->isConnected() ? "connect\u00e9" : "en attente");
                    }

                    sf::Text sub;
                    sub.setFont(font);
                    sub.setCharacterSize(13);
                    sub.setFillColor(sf::Color(200, 200, 220));
                    sub.setPosition(12.f, kInfoY + 30.f);
                    sub.setString(toSfString(helper));
                    window.draw(sub);
                }
            }
        }

        window.display();
    }

    return 0;
}
