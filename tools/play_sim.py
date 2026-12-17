"""Serve the offline simulator on localhost. No ROS or hardware interfaces."""

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path

import numpy as np

from airhockey_sim import Game, make_scenario, settings


class Session:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.config = settings()
        self.reset(bank=False, strike=True)

    def reset(self, bank, strike):
        shot = make_scenario(self.rng, *self.config[:2], bank=bank, randomized=True)
        self.game = Game(self.rng, shot, *self.config, strike=strike)

    def update(self, request):
        command = request.get('command')
        if command == 'reset':
            self.reset(bank=request.get('bank') is True, strike=request.get('strike') is True)
        elif command == 'step':
            target = request.get('paddle')  # null uses the production planner
            self.game.step(target)
        elif command != 'view':
            raise ValueError('unknown simulator command')
        game = self.game
        return {
            'size': [game.model.length, game.model.width],
            'goal': game.params.goal_width, 'line': game.params.line_x,
            'puck': [game.puck.x, game.puck.y, game.model.puck_radius],
            'paddle': [*game.paddle.tolist(), game.params.paddle_radius],
            'estimate': game.filter.state[:2].tolist() if game.filter.status == game.filter.TRACKING else None,
            'path': game.crossing.path if game.crossing else [],
            'time': game.time, 'contacts': game.contacts,
            'status': game.outcome or game.target.mode.name.lower(),
        }


def handler_for(session, page):
    class Handler(BaseHTTPRequestHandler):
        def send(self, status, message, media_type):
            self.send_response(status)
            self.send_header('Content-Type', media_type)
            self.send_header('Content-Length', str(len(message)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(message)

        def do_GET(self):
            if self.path == '/':
                self.send(200, page, 'text/html; charset=utf-8')
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != '/update':
                self.send_error(404)
                return
            origin = self.headers.get('Origin', '')
            if origin and origin != f'http://127.0.0.1:{self.server.server_port}':
                self.send_error(403)
                return
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 2048 or self.headers.get_content_type() != 'application/json':
                    raise ValueError('expected a small JSON object')
                self.connection.settimeout(2)
                request = json.loads(self.rfile.read(size))
                if not isinstance(request, dict):
                    raise ValueError('expected a JSON object')
                response = json.dumps(session.update(request), allow_nan=False)
                self.send(200, response.encode(), 'application/json')
            except (ValueError, TypeError, TimeoutError) as error:
                self.send(400, json.dumps({'error': str(error)}).encode(), 'application/json')

        def log_message(self, format, *args):
            pass

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    page = Path(__file__).with_name('simulator.html').read_bytes()
    with HTTPServer(('127.0.0.1', args.port), handler_for(Session(args.seed), page)) as server:
        print(f'Open http://127.0.0.1:{server.server_port} in a browser. Ctrl+C stops the simulator.', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
